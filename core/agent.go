// Package core 提供最小 Agent 循环：多轮历史 + 原生工具调用。
//
// 内核不内置任何系统提示词、技能或领域上下文；系统提示词和工具都由调用方注入。
package core

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"Agent_system/api"
	"Agent_system/tool"
)

// DefaultMaxSteps 是单轮用户输入内允许的最大模型/工具步数。
const DefaultMaxSteps = 32

// Agent 是一个最小对话循环。
type Agent struct {
	provider     api.AIProvider
	model        string
	tools        *tool.Registry
	systemPrompt string
	history      []api.Message
	maxSteps     int
}

// NewAgent 创建 Agent。tools 为 nil 时使用空注册表。
func NewAgent(provider api.AIProvider, model string, tools *tool.Registry) *Agent {
	if tools == nil {
		tools = tool.NewRegistry()
	}
	return &Agent{
		provider: provider,
		model:    model,
		tools:    tools,
		maxSteps: DefaultMaxSteps,
	}
}

// Model 返回当前模型名。
func (a *Agent) Model() string { return a.model }

// SetProvider 切换模型/供应商（保留对话历史）。
func (a *Agent) SetProvider(provider api.AIProvider, model string) {
	a.provider = provider
	a.model = model
}

// SetSystemPrompt 注入系统提示词；内核不会自动生成任何提示词。
func (a *Agent) SetSystemPrompt(prompt string) {
	a.systemPrompt = prompt
}

// SetMaxSteps 设置单轮最大步数。
func (a *Agent) SetMaxSteps(n int) {
	if n > 0 {
		a.maxSteps = n
	}
}

// Reset 清空对话历史。
func (a *Agent) Reset() {
	a.history = nil
}

// RunTurn 执行一轮用户输入，直到模型不再请求工具。
//
// onText 接收最终回答的流式增量（可为 nil）；onTool 在工具执行前收到名称与原始 JSON 参数（可为 nil）。
// 返回值是模型最后一轮的完整文本。
func (a *Agent) RunTurn(
	ctx context.Context,
	userText string,
	onText func(string),
	onTool func(name string, args json.RawMessage),
) (string, error) {
	if a.provider == nil {
		return "", fmt.Errorf("provider 未设置")
	}

	a.history = append(a.history, api.Message{Role: api.RoleUser, Content: userText})

	for step := 0; step < a.maxSteps; step++ {
		text, calls, err := a.streamOnce(ctx, onText)
		if err != nil {
			return "", err
		}

		a.history = append(a.history, api.Message{
			Role:      api.RoleAssistant,
			Content:   text,
			ToolCalls: calls,
		})
		if len(calls) == 0 {
			return text, nil
		}

		for _, call := range calls {
			if onTool != nil {
				onTool(call.Name, json.RawMessage(call.Arguments))
			}

			result, runErr := a.executeTool(ctx, call)
			if runErr != nil {
				if result != "" {
					result += "\n"
				}
				result += "错误: " + runErr.Error()
			}
			if result == "" {
				result = "(无输出)"
			}

			a.history = append(a.history, api.Message{
				Role:       api.RoleTool,
				ToolCallID: call.ID,
				Name:       call.Name,
				Content:    result,
			})
		}
	}

	return "", fmt.Errorf("单轮工具调用超过 %d 步上限", a.maxSteps)
}

// streamOnce 发起一次流式补全，收集文本与工具调用增量。
func (a *Agent) streamOnce(ctx context.Context, onText func(string)) (string, []api.ToolCall, error) {
	req := api.ChatRequest{
		Model:        a.model,
		SystemPrompt: a.systemPrompt,
		Messages:     a.history,
	}

	registered := a.tools.List()
	if len(registered) > 0 {
		req.Tools = make([]api.Tool, 0, len(registered))
		for _, t := range registered {
			req.Tools = append(req.Tools, api.Tool{
				Name:        t.Name(),
				Description: t.Description(),
				Parameters:  t.Parameters(),
			})
		}
	}

	chunks, errs := a.provider.ChatStream(ctx, req)

	var text strings.Builder
	type pendingCall struct {
		id   string
		name string
		args strings.Builder
	}
	byIndex := make(map[int]*pendingCall)
	var order []int

	for chunk := range chunks {
		if chunk.Delta != "" {
			text.WriteString(chunk.Delta)
			if onText != nil {
				onText(chunk.Delta)
			}
		}

		for _, delta := range chunk.ToolDeltas {
			call := byIndex[delta.Index]
			if call == nil {
				call = &pendingCall{}
				byIndex[delta.Index] = call
				order = append(order, delta.Index)
			}
			if delta.ID != "" {
				call.id = delta.ID
			}
			if delta.Name != "" {
				call.name = delta.Name
			}
			call.args.WriteString(delta.ArgumentFragment)
		}
	}

	var streamErr error
	for err := range errs {
		if err != nil {
			streamErr = err
		}
	}
	if streamErr != nil {
		return "", nil, streamErr
	}

	sort.Ints(order)
	calls := make([]api.ToolCall, 0, len(order))
	for _, index := range order {
		call := byIndex[index]
		calls = append(calls, api.ToolCall{
			ID:        call.id,
			Name:      call.name,
			Arguments: call.args.String(),
		})
	}

	return text.String(), calls, nil
}

func (a *Agent) executeTool(ctx context.Context, call api.ToolCall) (string, error) {
	t, ok := a.tools.Get(call.Name)
	if !ok {
		return "", fmt.Errorf("未知工具 %q", call.Name)
	}

	args := json.RawMessage(call.Arguments)
	if len(args) == 0 {
		args = json.RawMessage(`{}`)
	}
	if !json.Valid(args) {
		return "", fmt.Errorf("工具 %s 参数不是合法 JSON: %s", call.Name, call.Arguments)
	}

	return t.Execute(ctx, args)
}
