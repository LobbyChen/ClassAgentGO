package core

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"Agent_system/api"
	"Agent_system/tool"
)

// fakeProvider 按轮次回放 Chunk，并记录每次请求。
type fakeProvider struct {
	turns    [][]api.Chunk
	calls    int
	requests []api.ChatRequest
}

func (p *fakeProvider) ID() api.Provider { return api.ProviderOpenAI }

func (p *fakeProvider) Chat(context.Context, api.ChatRequest) (*api.ChatResponse, error) {
	return nil, nil
}

func (p *fakeProvider) ChatStream(_ context.Context, req api.ChatRequest) (<-chan api.Chunk, <-chan error) {
	p.requests = append(p.requests, req)
	if p.calls >= len(p.turns) {
		panic("fakeProvider: 没有更多预置轮次")
	}
	chunks := p.turns[p.calls]
	p.calls++

	ch := make(chan api.Chunk, len(chunks))
	errs := make(chan error, 1)
	for _, chunk := range chunks {
		ch <- chunk
	}
	close(ch)
	errs <- nil
	close(errs)
	return ch, errs
}

func TestRunTurnWithoutTools(t *testing.T) {
	p := &fakeProvider{turns: [][]api.Chunk{{{Delta: "你好"}}}}
	a := NewAgent(p, "test-model", nil)

	var streamed strings.Builder
	ans, err := a.RunTurn(context.Background(), "hi", func(s string) {
		streamed.WriteString(s)
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if ans != "你好" || streamed.String() != "你好" {
		t.Fatalf("ans=%q streamed=%q", ans, streamed.String())
	}
	if p.calls != 1 {
		t.Fatalf("calls = %d, want 1", p.calls)
	}
	if len(p.requests[0].Tools) != 0 {
		t.Fatalf("空注册表不应发送 tools: %#v", p.requests[0].Tools)
	}
	if len(a.history) != 2 {
		t.Fatalf("history 长度 = %d, want 2", len(a.history))
	}
}

func TestRunTurnSystemPromptInjection(t *testing.T) {
	p := &fakeProvider{turns: [][]api.Chunk{{{Delta: "ok"}}}}
	a := NewAgent(p, "test-model", nil)
	a.SetSystemPrompt("你是一个测试助手。")

	if _, err := a.RunTurn(context.Background(), "hi", nil, nil); err != nil {
		t.Fatal(err)
	}
	if p.requests[0].SystemPrompt != "你是一个测试助手。" {
		t.Fatalf("SystemPrompt = %q", p.requests[0].SystemPrompt)
	}
}

func TestRunTurnExecutesNativeTool(t *testing.T) {
	var gotArg string
	echo := tool.NewFunc(
		"echo",
		"回显文本",
		json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`),
		func(_ context.Context, args json.RawMessage) (string, error) {
			var in struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(args, &in); err != nil {
				return "", err
			}
			gotArg = in.Text
			return "echo:" + in.Text, nil
		},
	)
	reg := tool.NewRegistry()
	reg.Register(echo)

	p := &fakeProvider{turns: [][]api.Chunk{
		{{ToolDeltas: []api.ToolCallDelta{{
			Index:            0,
			ID:               "call_1",
			Name:             "echo",
			ArgumentFragment: `{"text":"hi"}`,
		}}}},
		{{Delta: "完成"}},
	}}
	a := NewAgent(p, "test-model", reg)

	var toolName string
	ans, err := a.RunTurn(context.Background(), "调用工具", nil, func(name string, args json.RawMessage) {
		toolName = name
	})
	if err != nil {
		t.Fatal(err)
	}
	if ans != "完成" {
		t.Fatalf("ans = %q", ans)
	}
	if p.calls != 2 {
		t.Fatalf("calls = %d, want 2", p.calls)
	}
	if toolName != "echo" || gotArg != "hi" {
		t.Fatalf("toolName=%q gotArg=%q", toolName, gotArg)
	}
	if len(p.requests[0].Tools) != 1 || p.requests[0].Tools[0].Name != "echo" {
		t.Fatalf("第一轮 tools 不对: %#v", p.requests[0].Tools)
	}
	if len(a.history) != 4 {
		t.Fatalf("history 长度 = %d, want 4", len(a.history))
	}
	if len(a.history[1].ToolCalls) != 1 || a.history[1].ToolCalls[0].ID != "call_1" {
		t.Fatalf("assistant tool_calls 不对: %#v", a.history[1].ToolCalls)
	}
	if a.history[2].Role != api.RoleTool || a.history[2].ToolCallID != "call_1" {
		t.Fatalf("tool 消息不对: %#v", a.history[2])
	}
	if a.history[2].Content != "echo:hi" {
		t.Fatalf("tool 结果 = %q", a.history[2].Content)
	}
}

func TestRunTurnUnknownToolReturnsErrorToModel(t *testing.T) {
	p := &fakeProvider{turns: [][]api.Chunk{
		{{ToolDeltas: []api.ToolCallDelta{{
			Index:            0,
			ID:               "call_x",
			Name:             "missing",
			ArgumentFragment: `{}`,
		}}}},
		{{Delta: "已处理"}},
	}}
	a := NewAgent(p, "test-model", nil)

	ans, err := a.RunTurn(context.Background(), "调用不存在的工具", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if ans != "已处理" {
		t.Fatalf("ans = %q", ans)
	}
	if !strings.Contains(a.history[2].Content, "未知工具") {
		t.Fatalf("错误应回填给模型: %q", a.history[2].Content)
	}
}

func TestRunTurnMaxSteps(t *testing.T) {
	p := &fakeProvider{turns: [][]api.Chunk{
		{{ToolDeltas: []api.ToolCallDelta{{
			Index:            0,
			ID:               "call_1",
			Name:             "echo",
			ArgumentFragment: `{}`,
		}}}},
	}}
	a := NewAgent(p, "test-model", tool.NewRegistry())
	a.SetMaxSteps(1)

	_, err := a.RunTurn(context.Background(), "loop", nil, nil)
	if err == nil || !strings.Contains(err.Error(), "上限") {
		t.Fatalf("err = %v, want 上限错误", err)
	}
}
