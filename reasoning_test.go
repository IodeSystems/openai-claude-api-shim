package shim

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// streamDetails collects every delta.reasoning_details item of an OpenAI
// stream, in order.
func streamDetails(t *testing.T, b []byte) []reasoningItem {
	t.Helper()
	var out []reasoningItem
	for _, ev := range strings.Split(string(b), "\n\n") {
		data, ok := strings.CutPrefix(strings.TrimSpace(ev), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var c oaiChunk
		if json.Unmarshal([]byte(data), &c) != nil {
			continue
		}
		for _, ch := range c.Choices {
			out = append(out, ch.Delta.ReasoningDetails...)
		}
	}
	return out
}

const redactedSSE = `event: message_start` + "\n" + `data: {"type":"message_start","message":{"id":"msg_2","model":"claude-x","usage":{"input_tokens":5}}}` + "\n\n" +
	`event: content_block_start` + "\n" + `data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"ENC=="}}` + "\n\n" +
	`event: content_block_stop` + "\n" + `data: {"type":"content_block_stop","index":0}` + "\n\n" +
	`event: content_block_start` + "\n" + `data: {"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":"","signature":""}}` + "\n\n" +
	`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"a "}}` + "\n\n" +
	`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"plan"}}` + "\n\n" +
	`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"SIG2"}}` + "\n\n" +
	`event: content_block_stop` + "\n" + `data: {"type":"content_block_stop","index":1}` + "\n\n" +
	`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}` + "\n\n" +
	`event: message_stop` + "\n" + `data: {"type":"message_stop"}` + "\n\n"

func TestStreamKeepsThinkingSignatureAsReasoningDetails(t *testing.T) {
	for _, step := range []int{1, len(anthropicSSE)} {
		var out bytes.Buffer
		s := Stream{emit: func(b []byte) { out.Write(b) }}
		for i := 0; i < len(anthropicSSE); i += step {
			s.Feed([]byte(anthropicSSE[i:min(i+step, len(anthropicSSE))]))
		}
		got := streamDetails(t, out.Bytes())
		want := []reasoningItem{thinkingItem(0, "let me see", "abc")}
		if len(got) != 1 || got[0] != want[0] {
			t.Errorf("step %d: reasoning_details = %+v, want %+v", step, got, want)
		}
		// The text still streams as reasoning_content, once.
		if p := parseOpenAIStream(t, out.Bytes()); p.reasoning != "let me see" {
			t.Errorf("step %d: reasoning_content = %q", step, p.reasoning)
		}
	}
}

func TestStreamKeepsRedactedThinkingInOrder(t *testing.T) {
	var out bytes.Buffer
	s := Stream{emit: func(b []byte) { out.Write(b) }}
	s.Feed([]byte(redactedSSE))
	got := streamDetails(t, out.Bytes())
	want := []reasoningItem{redactedItem(0, "ENC=="), thinkingItem(1, "a plan", "SIG2")}
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("reasoning_details = %+v, want %+v", got, want)
	}
}

func TestResponseKeepsThinkingSignatureAsReasoningDetails(t *testing.T) {
	body := `{"id":"msg_1","model":"claude-x","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1},
		"content":[{"type":"thinking","thinking":"hmm","signature":"S1"},{"type":"redacted_thinking","data":"D1"},{"type":"text","text":"hi"}]}`
	raw, err := Response([]byte(body), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var out oaiCompletion
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	m := out.Choices[0].Message
	want := []reasoningItem{thinkingItem(0, "hmm", "S1"), redactedItem(1, "D1")}
	if m.ReasoningContent != "hmm" || len(m.ReasoningDetails) != 2 || m.ReasoningDetails[0] != want[0] || m.ReasoningDetails[1] != want[1] {
		t.Errorf("message = %+v", m)
	}
}

func TestRequestReplaysSignedThinkingBeforeTextAndToolUse(t *testing.T) {
	req := translate(t, `{"model":"claude-x","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","content":"calling","reasoning_content":"unsigned text",
		 "reasoning_details":[
			{"type":"reasoning.text","text":"step 1","signature":"S1","format":"anthropic-claude-v1","index":0},
			{"type":"reasoning.encrypted","data":"D1","format":"anthropic-claude-v1","index":1},
			{"type":"reasoning.text","text":"no signature","index":2},
			{"type":"reasoning.summary","summary":"a summary","index":3},
			{"type":"reasoning.text","text":"other","signature":"X","format":"openai-responses-v1","index":4}],
		 "tool_calls":[{"id":"t1","type":"function","function":{"name":"f","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"t1","content":"ok"}]}`, Options{})
	a := req.Messages[1]
	if a.Role != "assistant" || len(a.Content) != 4 {
		t.Fatalf("assistant = %+v", a)
	}
	types := []string{a.Content[0].Type, a.Content[1].Type, a.Content[2].Type, a.Content[3].Type}
	if strings.Join(types, ",") != "thinking,redacted_thinking,text,tool_use" {
		t.Errorf("block order = %v", types)
	}
	if b := a.Content[0]; b.Thinking == nil || *b.Thinking != "step 1" || b.Signature != "S1" {
		t.Errorf("thinking = %+v", b)
	}
	if a.Content[1].Data != "D1" {
		t.Errorf("redacted = %+v", a.Content[1])
	}
}

func TestRequestDropsUnsignedThinking(t *testing.T) {
	raw, err := Request([]byte(`{"model":"claude-x","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","content":"done","reasoning_content":"thought",
		 "reasoning_details":[{"type":"reasoning.text","text":"thought","index":0}]}]}`), Options{})
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte(`thinking`)) || bytes.Contains(raw, []byte(`thought`)) {
		t.Errorf("unsigned thinking reached the Anthropic body: %s", raw)
	}
}

func TestSignedThinkingWithEmptyTextKeepsTheField(t *testing.T) {
	raw, err := Request([]byte(`{"model":"claude-x","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","content":"x","reasoning_details":[{"type":"reasoning.text","text":"","signature":"S"}]}]}`), Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`{"type":"thinking","thinking":"","signature":"S"}`)) {
		t.Errorf("body = %s", raw)
	}
}
