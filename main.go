// AgentSystem 最小 Go Agent Core 入口。
//
//	go run .                      # 文本会话 (model / reset / exit)
//	go run . ask "问题"           # 单轮问答
//	go run . models               # 列出可用模型
//	go run . -model 2 ...         # 指定模型序号/名称子串
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"Agent_system/core"
	"Agent_system/tool"
)

func main() {
	cfgPath := flag.String("cfg", "cfg.json", "模型配置文件")
	modelSel := flag.String("model", "", "模型序号或名称子串；留空随机选择")
	flag.Parse()

	entries, env, err := core.LoadModels(*cfgPath)
	exitOn(err)
	sel, err := core.PickModel(entries, firstNonEmpty(*modelSel, os.Getenv("AGENT_MODEL")))
	exitOn(err)
	provider, err := core.NewProvider(sel, env)
	exitOn(err)

	// 最小内核不注册任何内置工具；调用方可自行 tool.NewRegistry().Register(...)。
	registry := tool.NewRegistry()
	agent := core.NewAgent(provider, sel.ID, registry)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	args := flag.Args()
	mode := "chat"
	if len(args) > 0 {
		mode = strings.ToLower(args[0])
		args = args[1:]
	}

	switch mode {
	case "models":
		fmt.Println(core.FormatModelList(entries, sel, env))
	case "ask":
		text := strings.TrimSpace(strings.Join(args, " "))
		if text == "" {
			fmt.Fprintln(os.Stderr, "用法: ask <问题>")
			os.Exit(2)
		}
		runTurn(ctx, agent, text)
	default:
		chatREPL(ctx, agent, entries, env, sel)
	}
}

func chatREPL(ctx context.Context, agent *core.Agent, entries []core.ModelEntry, env map[string]string, sel core.ModelEntry) {
	fmt.Printf("模型: %s（共 %d 个可选，输入 model 查看/切换；reset 清上下文；exit 退出）\n", sel.Label(), len(entries))
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for {
		fmt.Print("> ")
		if !sc.Scan() {
			fmt.Println()
			return
		}
		line := strings.TrimSpace(sc.Text())
		switch {
		case line == "":
			continue
		case line == "exit" || line == "quit":
			return
		case line == "reset":
			agent.Reset()
			fmt.Println("(会话上下文已清空)")
		case line == "model" || strings.HasPrefix(line, "model "):
			arg := strings.TrimSpace(strings.TrimPrefix(line, "model"))
			if arg == "" {
				fmt.Println(core.FormatModelList(entries, sel, env))
				continue
			}
			next, err := core.PickModel(entries, arg)
			if err != nil {
				fmt.Println(err)
				continue
			}
			p, err := core.NewProvider(next, env)
			if err != nil {
				fmt.Println(err)
				continue
			}
			agent.SetProvider(p, next.ID)
			sel = next
			fmt.Println("已切换:", next.Label())
		default:
			runTurn(ctx, agent, line)
		}
	}
}

func runTurn(ctx context.Context, agent *core.Agent, text string) {
	streamed := false
	ans, err := agent.RunTurn(
		ctx,
		text,
		func(delta string) {
			streamed = true
			fmt.Print(delta)
		},
		func(name string, args json.RawMessage) {
			fmt.Printf("\n[工具] %s %s\n", name, string(args))
		},
	)
	if err != nil {
		fmt.Println("[错误]", err)
		return
	}
	if streamed {
		fmt.Println()
	} else if ans != "" {
		fmt.Println(ans)
	}
}

func exitOn(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
