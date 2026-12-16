"""Configuration dataclasses for the fine-tuning pipeline."""

from dataclasses import dataclass, field

#: Convention: LoRA alpha is 2× the rank. Centralised so CLI, recommendation,
#: and config all agree on the same multiplier.
LORA_ALPHA_MULTIPLIER: int = 2


@dataclass
class TrainConfig:
    """QLoRA SFT phase configuration.

    Core fields (``base_model``, ``datasets``, ``run_name``) are required;
    training hyper-parameters have sensible defaults.
    """

    base_model: str
    datasets: list[str]
    run_name: str
    output_dir: str | None = None
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    max_seq_len: int = 2048
    num_epochs: int = 1
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    max_samples: int | None = None
    max_memory: dict[str, str] | None = None
    # Dataset cleaning
    clean: bool = False
    dedup: bool = False
    min_tokens: int = 10
    max_tokens: int | None = None
    languages: list[str] | None = None
    max_special_ratio: float = 0.3
    trust_remote_code: bool = False
    revision: str | None = None
    #: Explicit LoRA target module names. When ``None`` the modules are
    #: discovered from the loaded model instead of being hard-coded.
    target_modules: list[str] | None = None
    #: Dataset format: ``"text"`` (flattened strings, backwards-compatible) or
    #: ``"messages"`` (structured chat rows with tool_calls/reasoning).
    format: str = "text"
    #: Label masking mode for the messages path: ``"full"`` (label every
    #: assistant span) or ``"cumulative"`` (label only the final span).
    mask_strategy: str = "full"
    #: Local v22 chat template path (overrides the tokenizer's bundled one).
    chat_template: str | None = None
    #: Template kwargs, passed explicitly so rendering is deterministic.
    enable_thinking: bool = True
    reasoning_effort: str = "xhigh"
    tool_call_format: str = "xml"


@dataclass
class QuantizeConfig:
    """GPTQ / W8A8 / FP8 quantization phase configuration."""

    bits: int = 8
    #: 128 is recommended for vLLM's ``gptq_marlin`` kernel (64, 32 and -1
    #: per-column are also supported).
    group_size: int = 128
    #: Activation-order reorders columns by activation magnitude before
    #: quantizing. GPTQModel 7.15 disables ``act_group_aware`` (per-group scale
    #: protection for activation-sink rows) when this is enabled, so the
    #: default follows the library's safer setting.
    desc_act: bool = False
    format: str = "w8a8"  # "gptq" | "w8a8" | "fp8"
    calibration_dataset: str = "fineweb-edu"
    #: 512 samples (the llm-compressor recipe recommendation) give SmoothQuant
    #: scales and GPTQ Hessians enough activation statistics for a
    #: quality-first artifact; calibration time scales linearly with this.
    n_calibration_samples: int = 512
    calibration_seq_len: int = 2048
    trust_remote_code: bool = False
    revision: str | None = None
    #: Apply the model's chat template to calibration texts when available.
    use_chat_template: bool = True
    #: Path to a local .jinja chat template that overrides the tokenizer's
    #: bundled one, so calibration matches the serving template.
    chat_template: str | None = None
    #: Template kwargs, passed explicitly so calibration matches training/serving.
    enable_thinking: bool = True
    reasoning_effort: str = "xhigh"
    tool_call_format: str = "xml"
    #: Fail if any quantizable layer is unexpectedly skipped.
    strict_layer_coverage: bool = True
    #: SmoothQuant smoothing intensity for W8A8 INT8 (0 = none, 1 = full).
    smoothing_strength: float = 0.8
    #: Module names/regex (``re:...``) excluded from W8A8 quantization.
    #: ``lm_head`` is traditionally left in full precision.
    ignore_layers: list[str] = field(default_factory=lambda: ["lm_head"])


@dataclass
class ModelInfo:
    """Metadata fetched from HuggingFace Hub for a model."""

    repo_id: str
    params_b: float
    model_type: str
    architectures: list[str]
    #: Bytes per parameter of the checkpoint dtype (for size estimates).
    dtype_bytes: int
    hidden_size: int | None = None
    num_layers: int | None = None
    #: Distinct values from ``layer_types`` (hybrid attention models).
    layer_types: list[str] = field(default_factory=list)
    #: Number of MoE experts, when the model is sparse.
    num_experts: int | None = None
    #: Resolved commit SHA of the fetched revision.
    revision: str | None = None


@dataclass
class Recommendation:
    """Recommended QLoRA SFT hyper-parameters for a given hardware + model."""

    lora_rank: int
    lora_alpha: int
    max_seq_len: int
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    epochs: int
    max_memory: dict[str, str] | None
    reasoning: list[str]
