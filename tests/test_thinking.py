import json

import liveness_agent as la


def test_json_inside_think_block_is_ignored():
    text = '<think>I could reply {"action": "video_info"} first...</think>\n{"action": "scan", "why": "x"}'
    assert la.parse_json(text)["action"] == "scan"


def test_truncated_think_block_yields_nothing():
    # 思考用完 max_tokens 被截斷: 沒有真正的回覆, 不能把思考裡的 JSON 當成動作
    assert la.parse_json('<think>maybe {"action": "video_info"} then') is None


def test_strip_think_keeps_reply():
    assert la.strip_think("<think>a\nb</think>\n{\"action\": \"scan\"}").strip() == '{"action": "scan"}'
    assert la.strip_think('{"action": "scan"}') == '{"action": "scan"}'


def test_thinking_not_kept_in_conversation(synthetic_evidence):
    seen = []
    replies = iter(['<think>' + 'long reasoning ' * 50 + '</think>{"action":"video_info","why":"a"}',
                    '{"action":"final","why":"b","answer":{}}'] * 3)

    def llm(messages):
        seen.append(json.dumps(messages))
        return next(replies)

    la.run_agent("v", synthetic_evidence, llm)
    assert len(seen) >= 2 and all("<think>" not in m for m in seen[1:])


def test_max_tokens_leaves_room_for_thinking_models():
    assert la.max_tokens_for("qwen3-14b") >= 4096
    assert la.max_tokens_for("qwen2.5:7b") == 500
    assert la.max_tokens_for("llama3.1:8b") == 500
