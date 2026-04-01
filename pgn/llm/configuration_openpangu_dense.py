from transformers.utils import logging
from transformers.configuration_utils import PretrainedConfig


logger = logging.get_logger(__name__)


class PanguEmbeddedConfig(PretrainedConfig):

    model_type = "PanguEmbedded"
    _auto_class = "AutoConfig"

    def __init__(
        self,
        vocab_size=153376,
        hidden_size=4096,
        intermediate_size=12800,
        num_hidden_layers=34,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=45892,
        tie_word_embeddings=False,
        rope_theta=16000000.0,
        bias=True,
        use_adapter=False,        # 是否启用 Adapter
        adapter_size=256,         # hideen_size / 16
        adapter_layers=None,      # 指定adapter插入的层
        adapter_interval=2,       # 每几层插一个adapter
        adapter_start_layer=2,    # adapter开始插入的最小的层
        use_lora=True,           # 是否启用 LoRA
        lora_rank=8,              # LoRA 的秩 (r)
        lora_alpha=16,            # LoRA 的缩放系数 (alpha)
        lora_dropout=0.05,        # LoRA 层的 Dropout
        lora_target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], # 默认作用于 Attention
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.bias = bias
        self.use_adapter = use_adapter
        self.adapter_size = adapter_size
        self.adapter_layers = adapter_layers
        self.adapter_interval = adapter_interval
        self.adapter_start_layer = adapter_start_layer
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
