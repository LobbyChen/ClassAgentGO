// 模型清单：从 cfg.json 的 modelProviders.openai[] 读取全部可用模型，
// 支持编号/名称子串选择与随机默认。
package core

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"net/url"
	"os"
	"strconv"
	"strings"

	"Agent_system/api"
)

// ModelEntry 对应 cfg.json 中一个可用模型条目。
type ModelEntry struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	BaseURL string `json:"baseUrl"`
	EnvKey  string `json:"envKey"`
}

// Host 返回 baseUrl 的主机名（展示用）。
func (m ModelEntry) Host() string {
	u, err := url.Parse(m.BaseURL)
	if err != nil {
		return m.BaseURL
	}
	return u.Host
}

// Label 是列表展示名：id @ host。
func (m ModelEntry) Label() string {
	return fmt.Sprintf("%s @ %s", m.ID, m.Host())
}

// APIKey 依次查 cfg.env、系统环境变量。
func (m ModelEntry) APIKey(env map[string]string) string {
	if k := env[m.EnvKey]; k != "" {
		return k
	}
	return os.Getenv(m.EnvKey)
}

// LoadModels 读取 JSON 配置文件，返回全部可用模型与其 env 密钥表。
func LoadModels(path string) ([]ModelEntry, map[string]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("读取模型配置 %s: %w", path, err)
	}
	var doc struct {
		Env            map[string]string `json:"env"`
		ModelProviders struct {
			OpenAI []ModelEntry `json:"openai"`
		} `json:"modelProviders"`
	}
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, nil, fmt.Errorf("解析模型配置 %s: %w", path, err)
	}
	if len(doc.ModelProviders.OpenAI) == 0 {
		return nil, nil, fmt.Errorf("配置 %s 中没有 modelProviders.openai 条目", path)
	}
	return doc.ModelProviders.OpenAI, doc.Env, nil
}

// PickModel 按 sel 选择模型：纯数字=序号(1 起)；否则对 id/name/baseUrl 做
// 不区分大小写子串匹配；sel 为空时随机选取一个。
func PickModel(entries []ModelEntry, sel string) (ModelEntry, error) {
	sel = strings.TrimSpace(sel)
	if sel == "" {
		return entries[rand.Intn(len(entries))], nil
	}
	if i, err := strconv.Atoi(sel); err == nil {
		if i >= 1 && i <= len(entries) {
			return entries[i-1], nil
		}
		return ModelEntry{}, fmt.Errorf("模型序号 %d 超出范围 1-%d", i, len(entries))
	}
	lower := strings.ToLower(sel)
	for _, m := range entries {
		hay := strings.ToLower(m.ID + "/" + m.Name + "/" + m.BaseURL)
		if strings.Contains(hay, lower) {
			return m, nil
		}
	}
	return ModelEntry{}, fmt.Errorf("找不到匹配 %q 的模型 (用 model 指令查看列表)", sel)
}

// NewProvider 为模型条目构建可用供应商客户端；密钥缺失时报错并给出提示。
func NewProvider(m ModelEntry, env map[string]string) (api.AIProvider, error) {
	key := m.APIKey(env)
	if key == "" {
		return nil, fmt.Errorf("模型 %s 缺少密钥: 请设置环境变量 %s 或在 cfg.json 的 env 中补全", m.Label(), m.EnvKey)
	}
	return api.NewOpenAIProvider(m.BaseURL, key, m.ID), nil
}

// FormatModelList 渲染带序号的模型清单（当前项以 * 标记）。
func FormatModelList(entries []ModelEntry, current ModelEntry, env map[string]string) string {
	var b strings.Builder
	for i, m := range entries {
		mark := "  "
		if m == current {
			mark = "* "
		}
		keyState := "密钥OK"
		if m.APIKey(env) == "" {
			keyState = "密钥缺失"
		}
		fmt.Fprintf(&b, "%s%d) %s [%s]\n", mark, i+1, m.Label(), keyState)
	}
	return strings.TrimRight(b.String(), "\n")
}
