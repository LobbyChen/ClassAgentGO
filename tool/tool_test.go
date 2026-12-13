package tool

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestNewFuncDefaults(t *testing.T) {
	f := NewFunc("echo", "回显", nil, func(context.Context, json.RawMessage) (string, error) {
		return "ok", nil
	})
	if f.Name() != "echo" || f.Description() != "回显" {
		t.Fatalf("元数据不对: %s / %s", f.Name(), f.Description())
	}
	if !strings.Contains(string(f.Parameters()), `"type"`) {
		t.Fatalf("默认参数 Schema 不对: %s", f.Parameters())
	}
	out, err := f.Execute(context.Background(), json.RawMessage(`{}`))
	if err != nil || out != "ok" {
		t.Fatalf("Execute = %q, %v", out, err)
	}
}

func TestRegistry(t *testing.T) {
	reg := NewRegistry()
	if reg.Len() != 0 {
		t.Fatal("新注册表应为空")
	}

	first := NewFunc("a", "A", nil, nil)
	second := NewFunc("b", "B", nil, nil)
	reg.Register(first, second, nil)
	reg.Register(NewFunc("", "空名称", nil, nil))

	if reg.Len() != 2 {
		t.Fatalf("Len = %d, want 2", reg.Len())
	}
	if got, ok := reg.Get("a"); !ok || got.Name() != "a" {
		t.Fatalf("Get(a) = %v, %v", got, ok)
	}
	if _, ok := reg.Get("missing"); ok {
		t.Fatal("不存在的工具应返回 false")
	}

	names := reg.Names()
	if len(names) != 2 || names[0] != "a" || names[1] != "b" {
		t.Fatalf("Names = %#v", names)
	}

	list := reg.List()
	if len(list) != 2 || list[0].Name() != "a" || list[1].Name() != "b" {
		t.Fatalf("List = %#v", list)
	}

	// 同名覆盖，顺序不变。
	reg.Register(NewFunc("a", "A2", nil, nil))
	list = reg.List()
	if len(list) != 2 || list[0].Description() != "A2" {
		t.Fatalf("覆盖后 List = %#v", list)
	}
}
