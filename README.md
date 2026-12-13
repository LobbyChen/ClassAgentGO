# AgentSystem

一个最小化的 Go Agent Core：只包含模型供应商抽象、Agent 循环、工具接口和 CLI。没有内置系统提示词、领域上下文、技能或语音模块。

## 结构

```text
Agent_system/
├── main.go              CLI：chat / ask / models
├── api/                 AIProvider 抽象 + OpenAI 兼容流式客户端
├── core/
│   ├── agent.go         最小 Agent 循环（多轮历史 + 原生工具调用）
│   └── models.go        从 cfg.json 读取模型清单与密钥
├── tool/
│   └── tool.go          Tool 接口 + 并发安全 Registry
├── cfg.example.json     配置模板
└── legacy/              旧版实现归档（不属于当前模块）
```

## 使用

```bash
cp cfg.example.json cfg.json   # 填入密钥
go run . models
go run . ask "你好"
go run .
```

会话内指令：`model` / `model 1` / `reset` / `exit`。

## 工具

内核不注册任何工具。

```go
registry := tool.NewRegistry()
registry.Register(tool.NewFunc(
    "echo",
    "原样返回输入文本",
    json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`),
    func(ctx context.Context, args json.RawMessage) (string, error) {
        var in struct{ Text string `json:"text"` }
        if err := json.Unmarshal(args, &in); err != nil {
            return "", err
        }
        return in.Text, nil
    },
))

agent := core.NewAgent(provider, model, registry)
```

`Agent.RunTurn(ctx, text, onText, onTool)` 使用 OpenAI 原生 `tools` 字段；模型返回的每个工具调用都会执行，结果以 `role=tool` 回填，然后继续下一步，直到模型不再调用工具。

## 系统提示词

内核不生成、不读取任何提示词文件。需要提示词时由调用方注入：

```go
agent.SetSystemPrompt("...")
```

## 配置

`cfg.json` 支持 `env` + `modelProviders.openai[]`：

```json
{
  "env": { "OPENAI_API_KEY": "sk-..." },
  "modelProviders": {
    "openai": [
      {
        "id": "gpt-4o-mini",
        "name": "GPT-4o mini",
        "baseUrl": "https://api.openai.com/v1",
        "envKey": "OPENAI_API_KEY"
      }
    ]
  }
}
```
