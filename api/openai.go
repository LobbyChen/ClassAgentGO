package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

type openAIRequest struct {
	Model             string                `json:"model"`
	Messages          []openAIMessage       `json:"messages"`
	Temperature       *float64              `json:"temperature,omitempty"`
	TopP              *float64              `json:"top_p,omitempty"`
	N                 *int                  `json:"n,omitempty"`
	Stream            bool                  `json:"stream,omitempty"`
	StreamOptions     *openAIStreamOptions  `json:"stream_options,omitempty"`
	Stop              any                   `json:"stop,omitempty"` // string or []string
	MaxTokens         *int                  `json:"max_tokens,omitempty"`
	PresencePenalty   *float64              `json:"presence_penalty,omitempty"`
	FrequencyPenalty  *float64              `json:"frequency_penalty,omitempty"`
	Logprobs          *bool                 `json:"logprobs,omitempty"`
	TopLogprobs       *int                  `json:"top_logprobs,omitempty"`
	ResponseFormat    *openAIResponseFormat `json:"response_format,omitempty"`
	Seed              *int64                `json:"seed,omitempty"`
	Tools             []openAITool          `json:"tools,omitempty"`
	ToolChoice        any                   `json:"tool_choice,omitempty"` // string or object
	ParallelToolCalls *bool                 `json:"parallel_tool_calls,omitempty"`
	User              string                `json:"user,omitempty"`
}

type openAIStreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

type openAIResponseFormat struct {
	Type       string          `json:"type"`
	JSONSchema json.RawMessage `json:"json_schema,omitempty"`
}

type openAIMessage struct {
	Role       Role             `json:"role"`
	Content    any              `json:"content,omitempty"` // string or []openAIContentPart
	Name       string           `json:"name,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
	ToolCalls  []openAIToolCall `json:"tool_calls,omitempty"`
}

type openAIContentPart struct {
	Type     string          `json:"type"`
	Text     string          `json:"text,omitempty"`
	ImageURL *openAIImageURL `json:"image_url,omitempty"`
}

type openAIImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"`
}

type openAITool struct {
	Type     string         `json:"type"`
	Function openAIFunction `json:"function"`
}

type openAIFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type openAIToolCall struct {
	Index    int                `json:"index,omitempty"`
	ID       string             `json:"id,omitempty"`
	Type     string             `json:"type"`
	Function openAIFunctionCall `json:"function"`
}

type openAIFunctionCall struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type openAIResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []openAIChoice `json:"choices"`
	Usage   *openAIUsage   `json:"usage,omitempty"`
}

type openAIChoice struct {
	Index        int             `json:"index"`
	Message      openAIMessage   `json:"message,omitempty"`
	Delta        openAIMessage   `json:"delta,omitempty"` // Stream only
	FinishReason string          `json:"finish_reason"`
	Logprobs     *LogprobsResult `json:"logprobs,omitempty"`
}

type openAIUsage struct {
	PromptTokens     int                `json:"prompt_tokens"`
	CompletionTokens int                `json:"completion_tokens"`
	TotalTokens      int                `json:"total_tokens"`
	PromptDetails    *openAIUsageDetail `json:"prompt_tokens_details,omitempty"`
}

type openAIUsageDetail struct {
	CachedTokens int `json:"cached_tokens"`
}

// OpenAIProvider 是 AIProvider 接口的 OpenAI 兼容实现。
type OpenAIProvider struct {
	baseURL    string
	apiKey     string
	model      string
	httpClient *http.Client
	orgID      string // 可选 Organization ID
}

// NewOpenAIProvider 创建一个新的 OpenAI 客户端。
// baseURL: API 地址，如 "https://api.openai.com/v1/chat/completions"
// apiKey: 认证密钥
// defaultModel: 缺省模型名
func NewOpenAIProvider(baseURL, apiKey, defaultModel string) *OpenAIProvider {
	baseURL = strings.TrimRight(baseURL, "/")
	switch {
	case strings.Contains(baseURL, "completions"):
		// 调用方已给出完整请求路径，保持原样。
	case strings.HasSuffix(baseURL, "/v1"):
		baseURL += "/chat/completions"
	case baseURL == "":
		baseURL = "https://api.openai.com/v1/chat/completions"
	default:
		baseURL = baseURL + "/v1/chat/completions"
	}
	return &OpenAIProvider{
		baseURL:    baseURL,
		apiKey:     apiKey,
		model:      defaultModel,
		httpClient: http.DefaultClient,
	}
}

// WithHTTPClient 允许自定义 HTTP Client（例如设置超时时间）。
func (p *OpenAIProvider) WithHTTPClient(client *http.Client) *OpenAIProvider {
	p.httpClient = client
	return p
}

// WithOrganization 设置 OpenAI Organization ID。
func (p *OpenAIProvider) WithOrganization(orgID string) *OpenAIProvider {
	p.orgID = orgID
	return p
}

func (p *OpenAIProvider) ID() Provider {
	return ProviderOpenAI
}

// buildRequest 将统一的 ChatRequest 转换为 OpenAI 协议的请求体。
func (p *OpenAIProvider) buildRequest(req ChatRequest, stream bool) (*openAIRequest, error) {
	model := req.Model
	if model == "" {
		model = p.model
	}

	oReq := &openAIRequest{
		Model:             model,
		Temperature:       req.Temperature,
		TopP:              req.TopP,
		N:                 req.N,
		Stream:            stream,
		MaxTokens:         req.MaxTokens,
		PresencePenalty:   req.PresencePenalty,
		FrequencyPenalty:  req.FrequencyPenalty,
		Logprobs:          req.Logprobs,
		TopLogprobs:       req.TopLogprobs,
		Seed:              req.Seed,
		ParallelToolCalls: req.ParallelToolCalls,
	}

	// 处理 Stop 序列
	if len(req.Stop) == 1 {
		oReq.Stop = req.Stop[0]
	} else if len(req.Stop) > 1 {
		oReq.Stop = req.Stop
	}

	// 处理 Stream Options
	if stream && req.StreamOptions != nil {
		oReq.StreamOptions = &openAIStreamOptions{
			IncludeUsage: req.StreamOptions.IncludeUsage,
		}
	}

	// 处理 Response Format
	if req.ResponseFormat != nil {
		oReq.ResponseFormat = &openAIResponseFormat{
			Type: string(req.ResponseFormat.Type),
		}
		if req.ResponseFormat.JSONSchema != nil {
			schemaBytes, _ := json.Marshal(req.ResponseFormat.JSONSchema)
			oReq.ResponseFormat.JSONSchema = schemaBytes
		}
	}

	// 处理 System Prompt
	var messages []openAIMessage
	if req.SystemPrompt != "" {
		messages = append(messages, openAIMessage{
			Role:    RoleSystem,
			Content: req.SystemPrompt,
		})
	}

	// 转换 Messages
	for _, msg := range req.Messages {
		oMsg := openAIMessage{
			Role:       msg.Role,
			Name:       msg.Name,
			ToolCallID: msg.ToolCallID,
		}

		// 处理多模态 Content
		if len(msg.ContentParts) > 0 {
			var parts []openAIContentPart
			for _, cp := range msg.ContentParts {
				part := openAIContentPart{Type: string(cp.Type)}
				if cp.Type == ContentTypeText {
					part.Text = cp.Text
				} else if cp.Type == ContentTypeImageURL && cp.ImageURL != nil {
					part.ImageURL = &openAIImageURL{
						URL:    cp.ImageURL.URL,
						Detail: cp.ImageURL.Detail,
					}
				}
				parts = append(parts, part)
			}
			oMsg.Content = parts
		} else {
			oMsg.Content = msg.Content
		}

		// 处理 Tool Calls
		if len(msg.ToolCalls) > 0 {
			for i, tc := range msg.ToolCalls {
				oMsg.ToolCalls = append(oMsg.ToolCalls, openAIToolCall{
					Index: i,
					ID:    tc.ID,
					Type:  "function",
					Function: openAIFunctionCall{
						Name:      tc.Name,
						Arguments: tc.Arguments,
					},
				})
			}
		}

		messages = append(messages, oMsg)
	}
	oReq.Messages = messages

	// 转换 Tools
	if len(req.Tools) > 0 {
		for _, t := range req.Tools {
			oReq.Tools = append(oReq.Tools, openAITool{
				Type: "function",
				Function: openAIFunction{
					Name:        t.Name,
					Description: t.Description,
					Parameters:  t.Parameters,
				},
			})
		}
	}

	// 处理 Tool Choice
	if req.ToolChoice != nil {
		if req.ToolChoice.Name != "" {
			oReq.ToolChoice = map[string]any{
				"type": "function",
				"function": map[string]string{
					"name": req.ToolChoice.Name,
				},
			}
		} else if req.ToolChoice.Mode != "" {
			oReq.ToolChoice = string(req.ToolChoice.Mode)
		}
	}

	return oReq, nil
}

// Chat 发起同步对话请求。
func (p *OpenAIProvider) Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	oReq, err := p.buildRequest(req, false)
	if err != nil {
		return nil, fmt.Errorf("build request failed: %w", err)
	}

	body, err := json.Marshal(oReq)
	if err != nil {
		return nil, fmt.Errorf("marshal request failed: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("create http request failed: %w", err)
	}

	p.setHeaders(httpReq)

	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("http do failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("openai api error (status %d): %s", resp.StatusCode, string(errBody))
	}

	var oResp openAIResponse
	if err := json.NewDecoder(resp.Body).Decode(&oResp); err != nil {
		return nil, fmt.Errorf("decode response failed: %w", err)
	}

	return p.convertResponse(&oResp), nil
}

// ChatStream 发起流式对话请求。
func (p *OpenAIProvider) ChatStream(ctx context.Context, req ChatRequest) (<-chan Chunk, <-chan error) {
	chunks := make(chan Chunk, 16)
	errs := make(chan error, 1)

	go func() {
		defer close(chunks)
		defer close(errs)

		oReq, err := p.buildRequest(req, true)
		if err != nil {
			errs <- fmt.Errorf("build stream request failed: %w", err)
			return
		}

		body, err := json.Marshal(oReq)
		if err != nil {
			errs <- fmt.Errorf("marshal stream request failed: %w", err)
			return
		}

		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL, bytes.NewReader(body))
		if err != nil {
			errs <- fmt.Errorf("create http request failed: %w", err)
			return
		}

		p.setHeaders(httpReq)
		httpReq.Header.Set("Accept", "text/event-stream")
		// 不要修改 http.DefaultClient 的全局 Timeout（会波及其他请求且并发不安全）。
		// 复制一份 client，仅为本次流式请求设置超时。
		client := *p.httpClient
		client.Timeout = time.Hour

		resp, err := client.Do(httpReq)
		if err != nil {
			errs <- fmt.Errorf("http do failed: %w", err)
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			errBody, _ := io.ReadAll(resp.Body)
			errs <- fmt.Errorf("openai api error (status %d): %s", resp.StatusCode, string(errBody))
			return
		}

		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadString('\n')
			if err != nil {
				if err == io.EOF {
					errs <- nil // 正常结束
					return
				}
				errs <- fmt.Errorf("read stream failed: %w", err)
				return
			}

			line = strings.TrimSpace(line)
			if line == "" || strings.HasPrefix(line, ":") {
				continue // 跳过空行和 SSE 注释
			}

			if !strings.HasPrefix(line, "data: ") {
				continue
			}

			data := strings.TrimPrefix(line, "data: ")
			if data == "[DONE]" {
				errs <- nil
				return
			}

			var oResp openAIResponse
			if err := json.Unmarshal([]byte(data), &oResp); err != nil {
				// 忽略无法解析的行，或记录日志
				continue
			}

			// 处理流式 Usage (当 include_usage=true 时，最后一个 chunk 可能只有 usage)
			if oResp.Usage != nil && len(oResp.Choices) == 0 {
				chunks <- Chunk{
					Usage: p.convertUsage(oResp.Usage),
				}
				continue
			}

			for _, choice := range oResp.Choices {
				chunk := Chunk{
					Index:        choice.Index,
					FinishReason: choice.FinishReason,
				}

				// 文本增量
				if str, ok := choice.Delta.Content.(string); ok {
					chunk.Delta = str
				}

				// 工具调用增量
				if len(choice.Delta.ToolCalls) > 0 {
					for _, tc := range choice.Delta.ToolCalls {
						chunk.ToolDeltas = append(chunk.ToolDeltas, ToolCallDelta{
							Index:            tc.Index,
							ID:               tc.ID,
							Name:             tc.Function.Name,
							ArgumentFragment: tc.Function.Arguments,
						})
					}
				}

				chunks <- chunk
			}
		}
	}()

	return chunks, errs
}

// ============================================================================
// 辅助方法
// ============================================================================

func (p *OpenAIProvider) setHeaders(req *http.Request) {
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+p.apiKey)
	if p.orgID != "" {
		req.Header.Set("OpenAI-Organization", p.orgID)
	}
}

func (p *OpenAIProvider) convertResponse(oResp *openAIResponse) *ChatResponse {
	resp := &ChatResponse{
		ID:    oResp.ID,
		Model: oResp.Model,
		Usage: p.convertUsage(oResp.Usage),
	}

	for _, c := range oResp.Choices {
		choice := ResponseChoice{
			Index:        c.Index,
			FinishReason: c.FinishReason,
			Logprobs:     c.Logprobs,
		}

		msg := Message{
			Role: c.Message.Role,
		}

		// 提取文本内容
		if str, ok := c.Message.Content.(string); ok {
			msg.Content = str
		}

		// 提取工具调用
		for _, tc := range c.Message.ToolCalls {
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID:        tc.ID,
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			})
		}

		choice.Message = msg
		resp.Choices = append(resp.Choices, choice)

		// 记录第一个 choice 的停止原因作为顶层 StopReason
		if resp.StopReason == "" {
			resp.StopReason = c.FinishReason
		}
	}

	return resp
}

func (p *OpenAIProvider) convertUsage(u *openAIUsage) *Usage {
	if u == nil {
		return nil
	}
	usage := &Usage{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      u.TotalTokens,
	}
	if u.PromptDetails != nil {
		usage.CachedTokens = u.PromptDetails.CachedTokens
	}
	return usage
}

// SupportsTools 实现 ToolCallingProvider 接口。
func (p *OpenAIProvider) SupportsTools() bool {
	return true
}
