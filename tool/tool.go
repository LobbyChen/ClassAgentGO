// Package tool 定义 Agent 可调用的最小工具契约与注册表。
//
// 这里不包含任何内置工具；调用方通过 Registry.Register 挂载自己的工具。
package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"sync"
)

// Tool 是 Agent 能调用的工具。
//
// Parameters 返回 JSON Schema（object），用于告诉模型参数形状；
// Execute 接收模型生成的 JSON 参数并返回文本结果。
type Tool interface {
	Name() string
	Description() string
	Parameters() json.RawMessage
	Execute(ctx context.Context, args json.RawMessage) (string, error)
}

// Func 用函数快速实现 Tool。
type Func struct {
	name        string
	description string
	parameters  json.RawMessage
	fn          func(context.Context, json.RawMessage) (string, error)
}

// NewFunc 创建一个函数工具。parameters 为空时使用空对象 Schema。
func NewFunc(
	name string,
	description string,
	parameters json.RawMessage,
	fn func(context.Context, json.RawMessage) (string, error),
) *Func {
	if len(parameters) == 0 {
		parameters = json.RawMessage(`{"type":"object","properties":{}}`)
	}
	return &Func{
		name:        name,
		description: description,
		parameters:  parameters,
		fn:          fn,
	}
}

func (f *Func) Name() string { return f.name }

func (f *Func) Description() string { return f.description }

func (f *Func) Parameters() json.RawMessage { return f.parameters }

func (f *Func) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	if f.fn == nil {
		return "", fmt.Errorf("工具 %s 未实现 Execute", f.name)
	}
	return f.fn(ctx, args)
}

// Registry 是并发安全的工具注册表。
type Registry struct {
	mu     sync.RWMutex
	byName map[string]Tool
	order  []string
}

// NewRegistry 创建空注册表。
func NewRegistry() *Registry {
	return &Registry{byName: make(map[string]Tool)}
}

// Register 注册若干工具；同名工具后注册者覆盖先注册者，并保留原有顺序。
func (r *Registry) Register(tools ...Tool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, t := range tools {
		if t == nil {
			continue
		}
		name := t.Name()
		if name == "" {
			continue
		}
		if _, exists := r.byName[name]; !exists {
			r.order = append(r.order, name)
		}
		r.byName[name] = t
	}
}

// Get 按名称取工具。
func (r *Registry) Get(name string) (Tool, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	t, ok := r.byName[name]
	return t, ok
}

// List 返回注册顺序的工具快照。
func (r *Registry) List() []Tool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]Tool, 0, len(r.order))
	for _, name := range r.order {
		if t, ok := r.byName[name]; ok {
			out = append(out, t)
		}
	}
	return out
}

// Names 返回排序后的工具名，便于展示与测试。
func (r *Registry) Names() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]string, 0, len(r.byName))
	for name := range r.byName {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// Len 返回已注册工具数量。
func (r *Registry) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.byName)
}
