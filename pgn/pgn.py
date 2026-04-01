import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch_npu  

from torch.npu.amp import autocast, GradScaler
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

# from q_former.registry import registry
from q_former.blip2 import Blip2Base, disabled_train

from q_former.dist_utils import download_cached_file
from q_former.utils import is_url

from llm.tokenization_openpangu import PanguTokenizer
from llm.configuration_openpangu_dense import PanguEmbeddedConfig
from llm.modeling_openpangu_dense import PanguEmbeddedForCausalLM

from q_former.q_former import Blip2QformerForPanGuMM
from q_former.projector import build_vision_projector

from q_former.pgnconfig import PGNMultiModalConfig, VisionProjectorConfig

# @registry.register_model("blip2_pangu")
IGNORE_INDEX = -100


class Blip2PanGu(Blip2Base):
    """
    BLIP2 PanGu model.
    Supported model types:
        - pretrained_pangu7b: pretrained model with PanGu7b

    """
    """
    Config:
        1.self.config == self.llm.config 盘古的config
        2.为了方便,我把一些配置从"pretrain_pangu"搬到了 self.mm_config == mm_config == PGNMultiModalConfig()中
    """
    def __init__(
        self,
        prompt0 = "You are a helpful navigation assistant. Based on what you see, please output the action you should take. Your output should only include: move forward, turn left 15 degrees, turn right 15 degrees, or stop.",
        prompt2 = "These are the scenes you saw and the actions you took:",
        prompt1 = "The last picture you see is what you see from your current location.",
        prompt_action = "action taken:",
        prompt_answer = "please take your action now:",
        max_txt_len = 4096,
        llm_hidden_size = 4096,
        device = None,
        mm_config = None,
        dtype = None
    ):
        super().__init__()
        target_device = device
        

        if mm_config is None:
            mm_config = PGNMultiModalConfig()
        self.mm_config = mm_config # 整个多模态模型的配置，由我们自主定义
        
        llm_kwargs: Dict[str, Any] = {}
        if dtype is None:
            dtype = self.mm_config.dtype
            llm_kwargs["torch_dtype"] = dtype  
            self.dtype = dtype
        else:
            llm_kwargs["torch_dtype"] = dtype  
            self.dtype = dtype

        if mm_config.load_llm_pretrained:
            self.llm: PanguEmbeddedForCausalLM = PanguEmbeddedForCausalLM.from_pretrained(
                mm_config.llm_path, **llm_kwargs
            )
        else:
            llm_config = PanguEmbeddedConfig.from_pretrained(mm_config.llm_path)
            self.llm = PanguEmbeddedForCausalLM(llm_config)
            if dtype is not None:
                self.llm.to(dtype=dtype)

        self.llm_config: PanguEmbeddedConfig = self.llm.config

        vocab_file = os.path.join(mm_config.llm_path, "tokenizer.model")
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(
                f"Could not find tokenizer.model at '{vocab_file}'. "
                "Make sure `llm_path` points to the OpenPangu checkpoint directory."
            )
        self.tokenizer = PanguTokenizer(vocab_file=vocab_file) # 加载盘古tokenizer 

        # 统一参数冻结/开启逻辑
        # for name, param in self.llm.named_parameters():
        #     param.requires_grad = False  # 默认全部冻结

        # pgn.py 或 ntrain.py 中
        self.llm.requires_grad_(False) # 1. 先冻结全身

        # 2. 开启 Embedding 层梯度 (为了后续能训练那 3 个 Token)
        self.llm.get_input_embeddings().weight.requires_grad = True
        self.llm.get_output_embeddings().weight.requires_grad = True

        # 开启 Adapter 梯度
        if self.llm.config.use_adapter:
            for name, param in self.llm.named_parameters():
                if "adapter" in name:
                    param.requires_grad = True
        
        # 开启 LoRA 梯度 (新增项)
        if self.llm.config.use_lora:
            for name, param in self.llm.named_parameters():
                if "lora_" in name: # 匹配 lora_A, lora_B
                    param.requires_grad = True


        print("\n------------------Trainable parameters:------------------\n")
        for name, param in self.llm.named_parameters():
            if param.requires_grad:
                print(f"{name} ")
                # break # 只打印第一个看看就行
        print("\n------------------End of trainable parameters------------------\n")

        self.vision_frontend = Blip2QformerForPanGuMM( 
            img_size=mm_config.image_size,
            drop_path_rate=0.0,
            use_grad_checkpoint=False,
            vit_precision=mm_config.vit_precision,
            freeze_vit=mm_config.freeze_vision,
            num_query_token=mm_config.num_query_token,
            load_vision_pretrained=mm_config.load_vision_pretrained,
            load_qformer_pretrained=mm_config.load_qformer_pretrained,
        )

        if llm_hidden_size is not None:
            proj_cfg = VisionProjectorConfig()
            self.pangu_proj = build_vision_projector(proj_cfg)
        else:
            raise ValueError('need projector!')

        self.max_txt_len = max_txt_len
        self.prompt0 = prompt0
        self.prompt1 = prompt1
        self.prompt2 = prompt2
        self.prompt_action = prompt_action
        self.prompt_answer = prompt_answer

        new_special_tokens = [
            "<|image_start|>", 
            "<|image_end|>", 
            "<|frame_sep|>" 
        ]

        # 使用 add_tokens 而不仅仅是 add_special_tokens
        num_added = self.tokenizer.add_tokens(new_special_tokens, special_tokens=True)
        logging.info(f"Added {num_added} new tokens to tokenizer")

        num_new_tokens = len(new_special_tokens)

        self.tokenizer.add_special_tokens(
            {'additional_special_tokens': new_special_tokens}
        )

        self.llm.resize_token_embeddings(len(self.tokenizer))

        # 调试：立即验证 ID 是否不再是 0
        for t in new_special_tokens:
            t_id = self.tokenizer.convert_tokens_to_ids(t)
            logging.info(f"Token {t} ID is {t_id}")

        # self.llm.requires_grad_(False)

        input_embeddings = self.llm.get_input_embeddings().weight.data
        output_embeddings = self.llm.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

        if target_device is not None:
            self.llm.to(target_device)
            self.vision_frontend.to(target_device)
            self.pangu_proj.to(target_device)
 
    @property
    def config(self):
        return self.llm_config

    def _trim_history_actions(
        self,
        question: str,
        answer: str,
        history_actions: List[str],
        num_images: int,
        eos_token_str: str,
    ) -> Tuple[List[str], int, int]:
        if not history_actions or not self.max_txt_len:
            return history_actions, num_images, 0

        image_start = "<|image_start|>"
        image_end = "<|image_end|>"
        frame_sep = "<|frame_sep|>"

        prefix = f"{self.prompt0}\n{question}\n{self.prompt2}\n{image_start}"
        suffix = f"{image_end}\n{self.prompt1}\n{image_start}{image_end}\n{self.prompt_answer}\n{answer}{eos_token_str}"

        prefix_len = len(self.tokenizer.encode(prefix, add_special_tokens=False))
        suffix_len = len(self.tokenizer.encode(suffix, add_special_tokens=False))
        sep_len = len(self.tokenizer.encode(frame_sep, add_special_tokens=False))
        bos_len = 1 if getattr(self.tokenizer, "add_bos_token", False) else 0

        action_chunks = [f"{self.prompt_action}{action}" for action in history_actions]
        action_lens = [len(self.tokenizer.encode(chunk, add_special_tokens=False)) for chunk in action_chunks]

        safety_margin = 8
        max_hist_tokens = self.max_txt_len - (prefix_len + suffix_len + bos_len + safety_margin)
        if max_hist_tokens <= 0:
            keep_actions = 1
        else:
            total = 0
            keep_actions = 0
            for length in reversed(action_lens):
                add = length + (sep_len if keep_actions > 0 else 0)
                if total + add > max_hist_tokens:
                    break
                total += add
                keep_actions += 1
            if keep_actions == 0:
                keep_actions = 1

        if keep_actions >= len(history_actions):
            return history_actions, num_images, 0

        trimmed_actions = history_actions[-keep_actions:]
        keep_num_images = min(num_images, keep_actions + 1)
        if keep_num_images < 2:
            return history_actions, num_images, 0

        keep_actions = min(keep_actions, keep_num_images - 1)
        trimmed_actions = trimmed_actions[-keep_actions:]
        image_start_idx = max(0, num_images - (keep_actions + 1))
        return trimmed_actions, keep_actions + 1, image_start_idx
        
    def forward(self, samples):
        image = samples["images"]
        dtype = self.vision_frontend.visual_encoder.patch_embed.proj.weight.dtype
        if image.dtype != dtype:
            image = image.to(dtype)

        num_images = samples["num_images"]
        b, n, c, h, w = image.shape  
        image_reshaped = image.view(b * n, c, h, w)
        q_hidden = self.vision_frontend(image_reshaped)
        inputs_pg = self.pangu_proj(q_hidden)
        img_seq_len = inputs_pg.shape[1] 
        img_dim = inputs_pg.shape[2]
        
        inputs_pg_reshaped = inputs_pg.view(b, n, img_seq_len, img_dim)

        answers = samples["answers"] # 现在是 " Reasoning: ... Action: move forward"
        questions = samples["questions"]
        history_actions = samples["history_actions"]

        text_list = []
        trimmed_num_images: List[int] = []
        trimmed_img_starts: List[int] = []
        
        eos_token_str = self.tokenizer.eos_token if self.tokenizer.eos_token else self.tokenizer.decode(self.tokenizer.eos_token_id)
        
        for i in range(b):
            cur_num_image = int(num_images[i].item()) if torch.is_tensor(num_images[i]) else int(num_images[i])
            cur_question = questions[i]
            cur_answer = answers[i]
            cur_hist_actions = history_actions[i]

            # 这里的 trim 逻辑需要确保不会把推理文本截断（如果 trim 基于字符数）
            cur_hist_actions, keep_num_images, img_start_idx = self._trim_history_actions(
                question=cur_question,
                answer=cur_answer,
                history_actions=cur_hist_actions,
                num_images=cur_num_image,
                eos_token_str=eos_token_str,
            )
            trimmed_num_images.append(keep_num_images)
            trimmed_img_starts.append(img_start_idx)

            sep_total = "<|frame_sep|>".join([f"{self.prompt_action}{action}" for action in cur_hist_actions])

            image_start = "<|image_start|>"
            image_end = "<|image_end|>"
            
            # 这里的 self.prompt_answer 之后拼接的就是 Reasoning + Action
            cur_text = f"{self.prompt0}\n{cur_question}\n{self.prompt2}\n{image_start}{sep_total}{image_end}\n{self.prompt1}\n{image_start}{image_end}\n{self.prompt_answer}\n{cur_answer}{eos_token_str}"
            text_list.append(cur_text)

        pg_tokens = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding="longest", 
            truncation=True,
            max_length=self.max_txt_len,           
        ).to(image.device)

        inputs_embeds = self.llm.model.embed_tokens(pg_tokens.input_ids)

        new_inputs_embeds = []
        new_attention_masks = []
        new_labels = []

        start_id = self.tokenizer.convert_tokens_to_ids("<|image_start|>")
        end_id = self.tokenizer.convert_tokens_to_ids("<|image_end|>")
        sep_id = self.tokenizer.convert_tokens_to_ids("<|frame_sep|>")

        for i in range(b): 
            cur_txt_embed = inputs_embeds[i] 
            cur_input_ids = pg_tokens.input_ids[i]
            valid_len = int(pg_tokens.attention_mask[i].sum().item())
            cur_input_ids = cur_input_ids[:valid_len]
            cur_txt_embed = cur_txt_embed[:valid_len]

            cur_num_image = int(trimmed_num_images[i])
            img_start_idx = int(trimmed_img_starts[i])
            cur_img_feats = inputs_pg_reshaped[i, img_start_idx:img_start_idx + cur_num_image]

            # --- [关键修改：精确计算 Answer Token 长度] ---
            # 这里的 cur_answer 已经包含了推理文本，我们需要计算它被 encode 后的实际 token 长度
            # 注意：PanGu tokenizer encode 可能会带上额外的 bos，所以用 add_special_tokens=False
            cur_ans_ids = self.tokenizer.encode(answers[i], add_special_tokens=False)
            # 加上 EOS 的长度
            ans_token_len = len(cur_ans_ids) + 1 

            start_indices = (cur_input_ids == start_id).nonzero(as_tuple=True)[0]
            end_indices = (cur_input_ids == end_id).nonzero(as_tuple=True)[0]
            sep_indices = (cur_input_ids == sep_id).nonzero(as_tuple=True)[0]

            # 构建多模态 Embed 序列
            hist_start_idx = start_indices[0]
            hist_end_idx = end_indices[0]

            segments = []
            segments.append(cur_txt_embed[:hist_start_idx+1])

            last_idx = hist_start_idx
            img_idx = 0
            for sep_idx in sep_indices:
                segments.append(cur_img_feats[img_idx])
                img_idx += 1
                segments.append(cur_txt_embed[last_idx+1 : sep_idx+1])
                last_idx = sep_idx
            
            segments.append(cur_img_feats[img_idx])
            img_idx += 1
            segments.append(cur_txt_embed[last_idx+1 : hist_end_idx+1])
            segments.append(cur_txt_embed[hist_end_idx+1 : start_indices[1]+1])
            segments.append(cur_img_feats[img_idx])
            segments.append(cur_txt_embed[end_indices[1]:])

            combined_embed = torch.cat(segments, dim=0)
            
            # --- [核心 Label 掩码逻辑] ---
            # 创建全 IGNORE_INDEX 的 label
            cur_label = torch.full((combined_embed.shape[0],), IGNORE_INDEX, dtype=torch.long, device=image.device)
            
            # 计算当前样本的实际拼接后的 token 序列（逻辑对齐）
            # 这里的目标是让最后 ans_token_len 个位置产生 Loss
            if ans_token_len > 0:
                # 获取拼接后的文本中，最后几个 token 的 ID
                # 重新计算 EOS 后的 ID 序列
                full_ans_ids = cur_ans_ids + [self.tokenizer.eos_token_id]
                
                # 填充到 label 的末尾。此时 label 包含了 Reasoning + Action
                cur_label[-ans_token_len:] = torch.tensor(full_ans_ids, dtype=torch.long, device=image.device)
            
            new_inputs_embeds.append(combined_embed)
            new_attention_masks.append(torch.ones(combined_embed.shape[0], dtype=torch.long, device=image.device))
            new_labels.append(cur_label)

        # Padding 批处理
        inputs_embeds = pad_sequence(new_inputs_embeds, batch_first=True, padding_value=0.0)
        attention_mask = pad_sequence(new_attention_masks, batch_first=True, padding_value=0)
        labels = pad_sequence(new_labels, batch_first=True, padding_value=IGNORE_INDEX)
        
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            labels=labels,
        )
        return {"loss": outputs.loss}

    @torch.no_grad()
    def generate(
        self,
        samples,
        num_beams=1,
        max_new_tokens=256, # <--- 关键修改点1：增加长度以容纳推理过程（建议128-256）
        min_length=1,
        repetition_penalty=1.0,
        length_penalty=1.0,
    ):
        """
        适配 Reasoning + Action 的推理生成函数
        """
        image = samples["images"]
        num_images = samples["num_images"]
        b, n, c, h, w = image.shape
        
        # 1. 视觉特征提取 (与 forward 保持严格一致)
        image_reshaped = image.view(b * n, c, h, w)
        q_hidden = self.vision_frontend(image_reshaped)
        inputs_pg = self.pangu_proj(q_hidden) 
        img_seq_len = inputs_pg.shape[1]
        img_dim = inputs_pg.shape[2]
        inputs_pg_reshaped = inputs_pg.view(b, n, img_seq_len, img_dim)

        questions = samples["questions"]
        history_actions = samples["history_actions"]

        # 2. 构造推理 Prompt 
        text_list = []
        trimmed_num_images = []
        trimmed_img_starts = []
        
        for i in range(b):
            cur_num_image = int(num_images[i].item()) if torch.is_tensor(num_images[i]) else int(num_images[i])
            cur_hist_actions, keep_num_images, img_start_idx = self._trim_history_actions(
                question=questions[i],
                answer="", 
                history_actions=history_actions[i],
                num_images=cur_num_image,
                eos_token_str="",
            )
            trimmed_num_images.append(keep_num_images)
            trimmed_img_starts.append(img_start_idx)

            sep_total = "<|frame_sep|>".join(
                [f"{self.prompt_action}{action}" for action in cur_hist_actions]
            )
            
            # 模板对齐 forward 逻辑
            cur_text = (
                f"{self.prompt0}\n{questions[i]}\n{self.prompt2}\n"
                f"<|image_start|>{sep_total}<|image_end|>\n"
                f"{self.prompt1}\n"
                f"<|image_start|><|image_end|>\n"
                f"{self.prompt_answer}\n" # 注意：这里通常是 "Answer:" 或 "Output:"
            )
            text_list.append(cur_text)

        # 3. Tokenize
        pg_tokens = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(image.device)
        
        inputs_embeds_raw = self.llm.model.embed_tokens(pg_tokens.input_ids)

        # 4. 交叉拼接图像 Embedding
        start_id = self.tokenizer.convert_tokens_to_ids("<|image_start|>")
        end_id = self.tokenizer.convert_tokens_to_ids("<|image_end|>")
        sep_id = self.tokenizer.convert_tokens_to_ids("<|frame_sep|>")

        new_inputs_embeds = []
        new_attention_masks = []

        for i in range(b):
            cur_txt_embed = inputs_embeds_raw[i]
            cur_input_ids = pg_tokens.input_ids[i]
            valid_len = int(pg_tokens.attention_mask[i].sum().item())
            cur_input_ids = cur_input_ids[:valid_len]
            cur_txt_embed = cur_txt_embed[:valid_len]

            cur_num_image = int(trimmed_num_images[i])
            img_start_idx = int(trimmed_img_starts[i])
            cur_img_feats = inputs_pg_reshaped[i, img_start_idx : img_start_idx + cur_num_image]

            start_indices = (cur_input_ids == start_id).nonzero(as_tuple=True)[0]
            end_indices = (cur_input_ids == end_id).nonzero(as_tuple=True)[0]
            sep_indices = (cur_input_ids == sep_id).nonzero(as_tuple=True)[0]

            segments = []
            segments.append(cur_txt_embed[:start_indices[0]+1])
            last_idx = start_indices[0]
            img_idx = 0
            for sep_idx in sep_indices:
                segments.append(cur_img_feats[img_idx])
                img_idx += 1
                segments.append(cur_txt_embed[last_idx+1 : sep_idx+1])
                last_idx = sep_idx
            
            segments.append(cur_img_feats[img_idx])
            img_idx += 1
            segments.append(cur_txt_embed[last_idx+1 : end_indices[0]+1])
            segments.append(cur_txt_embed[end_indices[0]+1 : start_indices[1]+1])
            segments.append(cur_img_feats[img_idx])
            segments.append(cur_txt_embed[end_indices[1]:])

            combined_embed = torch.cat(segments, dim=0)
            new_inputs_embeds.append(combined_embed)
            new_attention_masks.append(torch.ones(combined_embed.shape[0], dtype=torch.long, device=image.device))

        final_inputs_embeds = pad_sequence(new_inputs_embeds, batch_first=True, padding_value=0.0)
        final_attention_mask = pad_sequence(new_attention_masks, batch_first=True, padding_value=0)

        # 5. 调用 LLM 生成接口
        with torch.npu.amp.autocast(enabled=True):
            outputs = self.llm.generate(
                inputs_embeds=final_inputs_embeds,
                attention_mask=final_attention_mask,
                max_new_tokens=max_new_tokens, # 使用大的 token 数
                min_length=min_length,
                num_beams=num_beams,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                do_sample=False, 
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # 6. 解码与 Action 提取逻辑修改点
        decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        final_actions = []
        for text in decoded_outputs:
            # --- [关键修改点2：从 Reasoning 链中截取最终动作] ---
            # 假设你的 answer 格式是 "Reasoning: ... Action: move forward"
            if "Action:" in text:
                # 提取关键字 "Action:" 之后的内容
                action_part = text.split("Action:")[-1].strip().lower()
            else:
                # 兜底：如果模型没吐出关键字，则取最后一行
                action_part = text.strip().split('\n')[-1].lower()
            
            # 清理标点符号（如末尾的点号）
            clean_action = action_part.rstrip('.')
            
            # 严格对齐到 4 个标准动作之一，防止由于 Reasoning 干扰导致微小差异
            matched_action = ""
            for standard in ["move forward", "turn left 15 degrees", "turn right 15 degrees", "stop"]:
                if standard in clean_action:
                    matched_action = standard
                    break
            
            # 如果匹配失败，则返回原始清理后的文本
            final_actions.append(matched_action if matched_action else clean_action)

        return final_actions