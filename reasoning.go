package shim

// Thinking blocks, both ways, as OpenRouter's reasoning_details.
//
// Anthropic accepts a thinking block in a request only with the signature it
// gave, and with thinking on, the assistant turn that continues a tool loop
// must carry its thinking blocks. An OpenAI-shaped history has no field for a
// signature, so the blocks cross in the shape OpenRouter uses for the same
// models (openrouter.ai/docs/use-cases/reasoning-tokens):
//
//	thinking           {type: reasoning.text, text, signature, format, index}
//	redacted_thinking  {type: reasoning.encrypted, data, format, index}
//
// format is "anthropic-claude-v1"; index counts the items of one reply. A
// caller that keeps the items and sends them back on the assistant message
// (reasoning_details) gets the blocks back in the order they came, ahead of the
// message's text and tool_use. An item with no signature (or no data), a
// reasoning.summary, and an item another provider wrote (another format) are
// dropped: Anthropic would refuse the whole request for one of them.

import (
	"bytes"
	"encoding/json"
	"strings"
)

// reasoningFormat is the format OpenRouter names Anthropic's items with.
const reasoningFormat = "anthropic-claude-v1"

// reasoningItem is one reasoning_details element as this package writes it.
type reasoningItem struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	Signature string `json:"signature,omitempty"`
	Data      string `json:"data,omitempty"`
	Format    string `json:"format"`
	Index     int    `json:"index"`
}

func thinkingItem(index int, text, signature string) reasoningItem {
	return reasoningItem{Type: "reasoning.text", Text: text, Signature: signature, Format: reasoningFormat, Index: index}
}

func redactedItem(index int, data string) reasoningItem {
	return reasoningItem{Type: "reasoning.encrypted", Data: data, Format: reasoningFormat, Index: index}
}

// thinkingBlock is a thinking or redacted_thinking block of a stream, held
// until its content_block_stop: the signature arrives after the text.
type thinkingBlock struct {
	redacted  bool
	text      strings.Builder
	signature string
	data      string
}

func (s *Stream) open(index int, b *thinkingBlock) {
	if s.thinking == nil {
		s.thinking = map[int]*thinkingBlock{}
	}
	s.thinking[index] = b
}

// thinkingBlocks turns an assistant message's reasoning_details into the
// blocks Anthropic takes back, dropping what it would refuse. Not an array:
// nothing.
func thinkingBlocks(raw json.RawMessage) []antBlock {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '[' {
		return nil
	}
	var items []struct {
		Type      string `json:"type"`
		Text      string `json:"text"`
		Signature string `json:"signature"`
		Data      string `json:"data"`
		Format    string `json:"format"`
	}
	if json.Unmarshal(raw, &items) != nil {
		return nil
	}
	var out []antBlock
	for _, it := range items {
		if it.Format != "" && !strings.HasPrefix(it.Format, "anthropic-") {
			continue
		}
		switch {
		case it.Type == "reasoning.text" && it.Signature != "":
			text := it.Text
			out = append(out, antBlock{Type: "thinking", Thinking: &text, Signature: it.Signature})
		case it.Type == "reasoning.encrypted" && it.Data != "":
			out = append(out, antBlock{Type: "redacted_thinking", Data: it.Data})
		}
	}
	return out
}
