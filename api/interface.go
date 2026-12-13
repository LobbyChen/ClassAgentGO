// Package api 定义 AI 大模型供应商的统一接口，并提供 OpenAI 兼容实现。
package api

import (
	"context"
	"encoding/json"
)

// Provider 标识底层协议族，用于上层按名称装配客户端。
type Provider string

// 支持的供应商协议族。
const (
	ProviderOpenAI    Provider = "openai"
	ProviderAnthropic Provider = "anthropic"
)

// Role 对话消息角色。
type Role string

// 标准角色常量（与 OpenAI 协议一致；Anthropic 侧由客户端做协议映射）。
const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ContentType 内容块类型。
type ContentType string

const (
	ContentTypeText     ContentType = "text"
	ContentTypeImageURL ContentType = "image_url"
)

// ContentPart 消息内容的结构化分块，用于支持多模态输入。
// 当 Message.ContentParts 非空时，Message.Content 应被忽略。
type ContentPart struct {
	Type ContentType `json:"type"`
	// Text 文本内容（Type 为 text 时有效）。
	Text string `json:"text,omitempty"`
	// ImageURL 图片地址或 Base64 数据（Type 为 image_url 时有效）。
	ImageURL *ImageURL `json:"image_url,omitempty"`
}

// ImageURL 图片引用。
type ImageURL struct {
	// URL 可以是 http(s) 链接，也可以是 data URI (如 data:image/jpeg;base64,...)。
	URL string `json:"url"`
	// Detail 图片解析精度（low/high/auto），OpenAI 视觉模型特有，Anthropic 侧忽略。
	Detail string `json:"detail,omitempty"`
}

// ToolChoiceMode 预设的工具调用模式。
type ToolChoiceMode string

const (
	ToolChoiceNone     ToolChoiceMode = "none"     // 不使用工具
	ToolChoiceAuto     ToolChoiceMode = "auto"     // 模型自行决定
	ToolChoiceRequired ToolChoiceMode = "required" // 必须使用至少一个工具
)

// ToolChoice 控制模型如何调用工具。
// 若 Mode 不为空，则按模式执行；若 Name 不为空，则强制调用指定工具。
type ToolChoice struct {
	Mode ToolChoiceMode `json:"mode,omitempty"`
	Name string         `json:"name,omitempty"` // 强制调用的工具名
}

// ResponseFormatType 响应格式类型。
type ResponseFormatType string

const (
	ResponseFormatText       ResponseFormatType = "text"
	ResponseFormatJSONObject ResponseFormatType = "json_object"
	ResponseFormatJSONSchema ResponseFormatType = "json_schema"
)

// ResponseFormat 约束模型输出的格式。
type ResponseFormat struct {
	Type ResponseFormatType `json:"type"`
	// JSONSchema 当 Type 为 json_schema 时提供严格的 Schema 约束（OpenAI Structured Outputs）。
	JSONSchema *JSONSchemaDefinition `json:"json_schema,omitempty"`
}

// JSONSchemaDefinition 结构化输出 Schema 定义。
type JSONSchemaDefinition struct {
	Name   string          `json:"name"`
	Strict bool            `json:"strict,omitempty"`
	Schema json.RawMessage `json:"schema"` // JSON Schema 对象
}

// LogprobsResult 响应对数概率结果。
type LogprobsResult struct {
	Content []TokenLogprob `json:"content,omitempty"`
}

// TokenLogprob 单个 token 的概率信息。
type TokenLogprob struct {
	Token       string             `json:"token"`
	Logprob     float64            `json:"logprob"`
	Bytes       []int              `json:"bytes,omitempty"`
	TopLogprobs []TopLogprobDetail `json:"top_logprobs,omitempty"`
}

// TopLogprobDetail Top-N 候选 token 详情。
type TopLogprobDetail struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int   `json:"bytes,omitempty"`
}

// StreamOptions 控制 SSE 流的行为。
type StreamOptions struct {
	// IncludeUsage 是否在流结束时额外发送一个仅包含 Usage 的 Chunk（OpenAI 支持）。
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// ToolCall 模型发起的一次工具调用。
type ToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"` // JSON 对象字符串
}

// Tool 暴露给模型的工具定义。
type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"` // JSON Schema 对象
}

// Thinking 思考模式参数。
type Thinking struct {
	Enabled      *bool  `json:"enabled,omitempty"`
	Effort       string `json:"effort,omitempty"`        // low/medium/high -> OpenAI reasoning_effort
	BudgetTokens int    `json:"budget_tokens,omitempty"` // -> Anthropic thinking.budget_tokens
}

// Message 一条对话消息。
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content,omitempty"`
	// 多模态内容块。如果存在，优先于 Content 字段。
	ContentParts []ContentPart `json:"content_parts,omitempty"`
	Name         string        `json:"name,omitempty"`
	ToolCallID   string        `json:"tool_call_id,omitempty"`
	ToolCalls    []ToolCall    `json:"tool_calls,omitempty"`
	Reasoning    string        `json:"reasoning,omitempty"`
}

// ChatRequest 一次对话补全请求。
type ChatRequest struct {
	Model    string    `json:"model,omitempty"`
	Messages []Message `json:"messages"`
	// SystemPrompt 顶层系统提示词。
	// - Anthropic: 直接映射为请求体的顶层 "system" 字段（支持字符串或多块）。
	// - OpenAI: 客户端实现应在序列化时自动将其作为 Role="system" 的消息插入 Messages 头部。
	// 若此字段非空，Messages 列表中不应再包含 Role="system" 的消息以避免冲突。
	SystemPrompt string `json:"system_prompt,omitempty"`

	Tools             []Tool          `json:"tools,omitempty"`
	Thinking          *Thinking       `json:"thinking,omitempty"`
	Temperature       *float64        `json:"temperature,omitempty"`
	TopP              *float64        `json:"top_p,omitempty"`
	MaxTokens         *int            `json:"max_tokens,omitempty"`
	Stop              []string        `json:"stop,omitempty"`
	N                 *int            `json:"n,omitempty"`                 // 生成候选数（OpenAI）
	FrequencyPenalty  *float64        `json:"frequency_penalty,omitempty"` // [-2.0, 2.0]
	PresencePenalty   *float64        `json:"presence_penalty,omitempty"`  // [-2.0, 2.0]
	Seed              *int64          `json:"seed,omitempty"`              // 确定性生成种子
	Logprobs          *bool           `json:"logprobs,omitempty"`          // 是否返回对数概率
	TopLogprobs       *int            `json:"top_logprobs,omitempty"`      // 返回前 N 个候选 token 概率
	ResponseFormat    *ResponseFormat `json:"response_format,omitempty"`
	ToolChoice        *ToolChoice     `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool           `json:"parallel_tool_calls,omitempty"` // 是否允许并行工具调用
	StreamOptions     *StreamOptions  `json:"stream_options,omitempty"`
	// ProviderExtras 用于传递某供应商独有、不适合放入通用接口的参数。
	// Key 为参数名，Value 为任意可 JSON 序列化的值。
	// 例如：Anthropic 的 "metadata"、"top_k"；OpenAI 的 "user"、"store" 等。
	ProviderExtras map[string]any `json:"provider_extras,omitempty"`
}

// Usage token 用量统计。
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// 缓存相关（Anthropic prompt caching / OpenAI cached tokens）
	CachedTokens     int `json:"cached_tokens,omitempty"`
	ReadCacheTokens  int `json:"read_cache_tokens,omitempty"`  // Anthropic cache_read_input_tokens
	WriteCacheTokens int `json:"write_cache_tokens,omitempty"` // Anthropic cache_creation_input_tokens
}

// ChatResponse 统一的非流式对话响应。
// 封装了 Message、Usage 及元数据，以完整对齐 OpenAI / Anthropic 响应体。
type ChatResponse struct {
	// ID 响应唯一标识。
	ID string `json:"id"`
	// Model 实际使用的模型名（可能被供应商重定向）。
	Model string `json:"model"`
	// Choices 生成的候选回复。
	Choices []ResponseChoice `json:"choices"`
	// Usage Token 消耗统计。
	Usage *Usage `json:"usage,omitempty"`
	// StopReason 统一停止原因（映射自 OpenAI finish_reason 或 Anthropic stop_reason）。
	StopReason string `json:"stop_reason,omitempty"`
}

// ResponseChoice 响应中的一个候选。
type ResponseChoice struct {
	Index        int             `json:"index"`
	Message      Message         `json:"message"`
	FinishReason string          `json:"finish_reason,omitempty"`
	Logprobs     *LogprobsResult `json:"logprobs,omitempty"`
}

// ToolCallDelta 流式工具调用增量。
type ToolCallDelta struct {
	Index            int    `json:"index"`
	ID               string `json:"id,omitempty"`
	Name             string `json:"name,omitempty"`
	ArgumentFragment string `json:"argument_fragment,omitempty"`
}

// Chunk 流式补全的一个增量分片。
type Chunk struct {
	Index          int             `json:"index"`
	Delta          string          `json:"delta,omitempty"`
	ReasoningDelta string          `json:"reasoning_delta,omitempty"`
	ToolDeltas     []ToolCallDelta `json:"tool_deltas,omitempty"`
	FinishReason   string          `json:"finish_reason,omitempty"`
	// 流式最后阶段可能携带的 Usage 信息（需开启 StreamOptions.IncludeUsage）。
	Usage *Usage `json:"usage,omitempty"`
	// Logprobs 流式增量。
	Logprobs *LogprobsResult `json:"logprobs,omitempty"`
}

// AIProvider 是任意大模型供应商的统一抽象。
// 实现方必须并发安全，凭据与配置在构造时注入，运行期只读。
type AIProvider interface {
	// ID 返回供应商协议族标识。
	ID() Provider

	// Chat 发起一次对话补全并等待完整结果；ctx 取消时提前返回。
	Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error)

	// ChatStream 以流式方式发起对话补全。
	ChatStream(ctx context.Context, req ChatRequest) (<-chan Chunk, <-chan error)
}

// ToolCallingProvider 支持原生工具调用的供应商。
type ToolCallingProvider interface {
	AIProvider
	SupportsTools() bool
}

// SupportsTools 判断某 provider 是否支持原生工具调用。
func SupportsTools(p AIProvider) bool {
	tcp, ok := p.(ToolCallingProvider)
	return ok && tcp.SupportsTools()
}

// Capability 标识供应商/模型支持的能力。
type Capability string

const (
	CapabilityVision        Capability = "vision"            // 多模态图像理解
	CapabilityToolCalling   Capability = "tool_calling"      // 原生工具调用
	CapabilityJSONMode      Capability = "json_mode"         // JSON Object 响应格式
	CapabilityStructuredOut Capability = "structured_output" // 严格 JSON Schema 输出
	CapabilityThinking      Capability = "thinking"          // 深度思考/推理模式
	CapabilityLogprobs      Capability = "logprobs"          // 对数概率
	CapabilityParallelTools Capability = "parallel_tools"    // 并行工具调用
	CapabilityPromptCaching Capability = "prompt_caching"    // 提示词缓存
)

// CapableProvider 可选接口，用于运行时探测当前模型支持的特性。
type CapableProvider interface {
	AIProvider
	// Supports 报告当前配置的模型是否支持指定的能力。
	Supports(cap Capability) bool
}

// Supports 辅助函数，安全地检查能力。
func Supports(p AIProvider, cap Capability) bool {
	cp, ok := p.(CapableProvider)
	return ok && cp.Supports(cap)
}
