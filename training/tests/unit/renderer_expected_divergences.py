"""Per-(renderer, scenario) expected divergences for the property suite.

Each map is keyed ``(renderer_name, scenario_id)`` and gates ONE invariant in
:mod:`test_renderer_properties` with a ``pytest.mark.xfail(strict=True)``:

* ``HF_EXPECTED_DIVERGENCES`` — HF byte-parity (invariants 1 & 2): the renderer
  and ``apply_chat_template`` tokenize the same messages differently, or one
  side raises/rejects the input. Tool scenarios are byte-compared too (the HF
  reference gets ``tools=`` and the renderer gets its own tool block), so a
  renderer whose tool-declaration formatting diverges is recorded here rather
  than exempted.
* ``TEXT_EXPECTED_DIVERGENCES`` — the render->parse round-trip does not recover
  the visible assistant text (invariant 3, text leg).
* ``PARSE_EXPECTED_DIVERGENCES`` — the renderer's own parser cannot read back
  the structured content (tool_calls / thinking) it emitted for the FINAL
  assistant turn (invariant 3, structured leg). Self-consistency, not HF.
* ``HISTORICAL_PARSE_EXPECTED_DIVERGENCES`` — same, for a HISTORICAL assistant
  turn (intermediate tool/reasoning turns).
* ``OBSERVATION_EXPECTED_DIVERGENCES`` — the supervised observation != the
  generation prompt of the prefix (invariant 3, ob==gen leg).
* ``EXTENSION_EXPECTED_DIVERGENCES`` — the renderer violates the sequence
  extension (KV-cache prefix) property for a scenario (invariant 4).

Because ``strict=True``, a divergence that gets FIXED flips the xfail to an
XPASS and fails the suite, forcing the stale entry to be removed here — the map
can never silently rot.

Empirically derived: every entry is produced by replaying the harness's own
invariant checks against the full ``RENDERER_MATRIX`` x scenario grid against
the committed renderers (see ``sweep`` in the PR description). It is not
hand-guessed. A ``(renderer, scenario)`` pair may legitimately appear in more
than one map when it diverges on more than one invariant (e.g. a renderer whose
tool declaration diverges from HF *and* whose parser does not read the tool call
back); the maps are intentionally NOT disjoint.

Deliberately NOT listed here (handled elsewhere):

* deepseek_v4 HF parity — its preview tokenizer ships no ``chat_template``
  (``has_hf_chat_template=False``), so the HF legs are not collected at all.
"""

from __future__ import annotations

_QWEN2_5_TOOL_TEMPLATE_DIVERGENCE = (
    "the V1-compatible renderer preserves literal double braces in the "
    "tool-call example, while the moving public HF main template uses single "
    "braces"
)

_GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE = (
    "build_tool_prefixed_messages folds an explicit empty system message into "
    "system_prompt='', dropping the trailing newline separator the GLM template "
    "emits for an empty system turn with tools."
)
_QWEN3_EMPTY_SYSTEM_TOOLS_DIVERGENCE = (
    "build_tool_prefixed_messages folds an explicit empty system message into "
    "system_prompt='', so Qwen3 emits '\\n# Tools' instead of the HF template's "
    "'\\n\\n\\n# Tools'."
)

_DEEPSEEK_V41_UNSUPPORTED_DEVELOPER = (
    "DeepseekV4Renderer raises ValueError on the 'developer' role (unsupported); "
    "there is no rendered output to byte-compare against the template."
)

HF_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
    **{
        (renderer, scenario): reason
        for renderer in ("deepseek_v41", "deepseek_v41_low", "deepseek_v41_high", "deepseek_v41_max")
        for scenario, reason in (
            ("developer_first", _DEEPSEEK_V41_UNSUPPORTED_DEVELOPER),
            ("developer_midconversation", _DEEPSEEK_V41_UNSUPPORTED_DEVELOPER),
            ("developer_with_tools", _DEEPSEEK_V41_UNSUPPORTED_DEVELOPER),
        )
    },
    ("gemma4", "developer_with_tools"): "build_tool_prefixed_messages leaves a leading developer turn unfolded, so Gemma 4 emits tool declarations in an empty system turn ahead of the developer turn instead of after it like HF.",
    ("gemma4_thinking", "developer_with_tools"): "build_tool_prefixed_messages leaves a leading developer turn unfolded, so Gemma 4 emits tool declarations in an empty system turn ahead of the developer turn instead of after it like HF.",
    ("glm5_interleaved", "developer_first"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_interleaved", "developer_midconversation"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_interleaved", "developer_with_tools"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_interleaved", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm5_interleaved", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm5_preserve_thinking", "developer_first"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_preserve_thinking", "developer_midconversation"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_preserve_thinking", "developer_with_tools"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm5_preserve_thinking", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm5_preserve_thinking", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm_moe_dsa_interleaved", "developer_first"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_interleaved", "developer_midconversation"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_interleaved", "developer_with_tools"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_interleaved", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm_moe_dsa_interleaved", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm_moe_dsa_preserve_thinking", "developer_first"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_preserve_thinking", "developer_midconversation"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_preserve_thinking", "developer_with_tools"): "GLM5 renderer raises ValueError on the 'developer' role (unsupported); there is no rendered output to byte-compare against the template.",
    ("glm_moe_dsa_preserve_thinking", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm_moe_dsa_preserve_thinking", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm53", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm53", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm53_flash_low", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm53_flash_low", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm53_flash_high", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm53_flash_high", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    ("glm53_flash_max", "empty_system_with_tools"): _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("glm53_flash_max", "tool_result_pending_answer"): "renderer/template rejects this input: 'str object' has no attribute 'items'",
    **{
        (renderer, scenario): reason
        for renderer in ("glm54", "glm54_preserve_thinking", "glm54_interleaved", "glm54_low", "glm54_high", "glm54_max")
        for scenario, reason in (
            ("empty_system_with_tools", _GLM_EMPTY_SYSTEM_TOOLS_DIVERGENCE),
            ("tool_result_pending_answer", "renderer/template rejects this input: 'str object' has no attribute 'items'"),
        )
    },
    ("inkling2", "empty_system_with_tools"): "build_tool_prefixed_messages folds an explicit empty system message into system_prompt='', so Inkling 2 omits the empty system message block the HF template emits after tools.",
    ("inkling2", "literal_control_text"): "Inkling 2 encodes marker spellings inside payloads as ordinary text, like the publisher's tml-renderers and the serving formatter, so user text cannot forge a block; HF's tokenizer turns them into special tokens.",
    ("inkling2_disable_thinking", "empty_system_with_tools"): "build_tool_prefixed_messages folds an explicit empty system message into system_prompt='', so Inkling 2 omits the empty system message block the HF template emits after tools.",
    ("inkling2_disable_thinking", "literal_control_text"): "Inkling 2 encodes marker spellings inside payloads as ordinary text, like the publisher's tml-renderers and the serving formatter, so user text cannot forge a block; HF's tokenizer turns them into special tokens.",
    # These legacy variants retain the system preamble used by saved jobs.
    **{
        (renderer, scenario): "Legacy K2.5 inserts the default Kimi system message when the system prompt is absent or empty."
        for renderer in ("kimi_k25", "kimi_k25_disable_thinking")
        for scenario in (
            "single_user", "literal_control_text", "leading_newline_user",
            "trailing_newline_user", "tab_indented_user", "whitespace_only_user",
            "multipart_user_text", "developer_first", "developer_midconversation",
            "mid_conversation_system", "consecutive_user", "tool_with_response_schema",
            "tool_result_pending_answer", "developer_with_tools", "empty_system_with_tools",
        )
    },
    ("kimi_k25", "history_thinking"): "Legacy K2.5 inserts the default system message before the history.",
    ("kimi_k27_code", "multipart_user_text"): "The renderer tokenizes each part separately while HF joins the text first.",
    ("kimi_k27_code", "multipart_thinking_text"): "The renderer preserves structured thinking while HF emits an empty think block.",
    ("kimi_k27_code", "empty_system_with_tools"): "The legacy tool prefix omits the empty system message retained by HF.",
    ("kimi_k25_interleaved", "thinking_tool_then_answer"): "supervised mode intentionally preserves reasoning_content inside <think> for the last conversational round (tool-call + answer turns) so SFT does not train on empty think blocks; the Kimi K2.5 HF template's hist_msgs branch always emits empty <think></think> and drops reasoning_content. A train-time policy choice, not a tool-declaration/call formatting bug.",
    ("kimi_k25_interleaved", "multipart_user_text"): "Kimi's template concatenates multipart user text before tokenization, while the renderer tokenizes each part separately; decoded bytes match but token boundaries can differ.",
    ("kimi_k26_interleaved", "multipart_user_text"): "Kimi's template concatenates multipart user text before tokenization, while the renderer tokenizes each part separately; decoded bytes match but token boundaries can differ.",
    ("kimi_k26_preserve_thinking", "multipart_user_text"): "Kimi's template concatenates multipart user text before tokenization, while the renderer tokenizes each part separately; decoded bytes match but token boundaries can differ.",
    ("kimi_k27_code_preserved", "multipart_thinking_text"): "thinking-channel rendering diverges from apply_chat_template",
    ("kimi_k27_code_preserved", "multipart_user_text"): "renderer diverges from apply_chat_template for this scenario",
    ("minimax_m2", "consecutive_system"): "the MiniMax-M2 template demotes a second/mid-conversation system message to a 'user' turn, while the renderer keeps it as a system turn.",
    ("minimax_m2", "developer_first"): "developer role not remapped: the renderer emits a 'developer' header while the MiniMax-M2 template renders it as a 'user' turn.",
    **{
        (name, "multipart_thinking_text"): (
            "The renderer preserves structured thinking content parts into to=self<|message|>...<|eom|> "
            "for normalized datasets and parse_response round-trips, whereas the HF chat_template.jinja "
            "only reads top-level reasoning_content/reasoning fields and drops thinking content parts."
        )
        for name in (
            "muse_glimmer_1p5",
            "muse_glimmer_1p5_low",
            "muse_glimmer_1p5_medium",
            "muse_glimmer_1p5_high",
            "muse_glimmer_1p5_xhigh",
        )
    },
    ("minimax_m2", "developer_midconversation"): "developer role not remapped: the renderer emits a 'developer' header while the MiniMax-M2 template renders it as a 'user' turn.",
    ("minimax_m2", "developer_with_tools"): "developer role not remapped: the renderer emits a 'developer' header while the MiniMax-M2 template renders it as a 'user' turn.",
    ("minimax_m2", "leading_newline_user"): "leading/whitespace-only content merges with the MiniMax-M2 user-header newline differently than the renderer, which keeps the newlines split.",
    ("minimax_m2", "mid_conversation_system"): "the MiniMax-M2 template demotes a second/mid-conversation system message to a 'user' turn, while the renderer keeps it as a system turn.",
    ("minimax_m2", "tool_result_pending_answer"): "renderer/template rejects this input: NotImplementedError",
    ("minimax_m2", "whitespace_only_user"): "leading/whitespace-only content merges with the MiniMax-M2 user-header newline differently than the renderer, which keeps the newlines split.",
    ("minimax_m3", "developer_with_tools"): "build_tool_prefixed_messages passes system_prompt='' for a leading developer message, so MiniMax M3 injects its default developer prompt with tools and drops the caller's developer turn instead of attaching tools to it like HF.",
    ("nemotron3", "leading_newline_user"): "renderer diverges from apply_chat_template for this scenario",
    ("nemotron3", "multipart_user_text"): "renderer diverges from apply_chat_template for this scenario",
    ("nemotron3", "tool_result_pending_answer"): "renderer/template rejects this input: Can only get item pairs from a mapping.",
    ("nemotron35_vl", "tool_result_pending_answer"): "the vendor template expects mapping-valued tool arguments.",
    ("nemotron35_vl_disable_thinking", "tool_result_pending_answer"): "the vendor template expects mapping-valued tool arguments.",
    ("qwen2_5", "assistant_content_plus_tool_call"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "dangling_tool_call"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "developer_with_tools"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "dict_tool_args"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "empty_args_tool_call"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "empty_system_with_tools"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "json_string_tool_args"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "nested_json_tool_result"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "nested_tool_call_args"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "parallel_tool_calls"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "parallel_tool_results_reversed"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "react_two_round_tool_results"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "single_tool_call"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "tool_call_then_answer"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "tool_only_empty_content"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "tool_result_pending_answer"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen2_5", "tool_with_response_schema"): _QWEN2_5_TOOL_TEMPLATE_DIVERGENCE,
    ("qwen3", "developer_first"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3", "developer_midconversation"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3", "developer_with_tools"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3", "empty_system_with_tools"): _QWEN3_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("qwen3", "leading_newline_user"): "leading/whitespace-only content merges with the Qwen3-8B user-header newline into a single '\\n\\n\\n'-style token in the template, while the renderer keeps the header and body newlines as separate tokens.",
    ("qwen3", "multipart_user_text"): "the Qwen3-8B template drops list (multi-part) message content entirely (it only renders string content), while the renderer joins the text parts.",
    ("qwen3", "whitespace_only_user"): "leading/whitespace-only content merges with the Qwen3-8B user-header newline into a single '\\n\\n\\n'-style token in the template, while the renderer keeps the header and body newlines as separate tokens.",
    ("qwen3_6_interleaved", "consecutive_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_interleaved", "developer_first"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_interleaved", "developer_midconversation"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_interleaved", "developer_with_tools"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_interleaved", "leading_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_interleaved", "mid_conversation_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_interleaved", "tab_indented_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_interleaved", "trailing_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_interleaved", "whitespace_only_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_interleaved", "whitespace_trim"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_disable_thinking_interleaved", "consecutive_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_disable_thinking_interleaved", "developer_first"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_disable_thinking_interleaved", "developer_midconversation"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_disable_thinking_interleaved", "developer_with_tools"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_disable_thinking_interleaved", "leading_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_disable_thinking_interleaved", "mid_conversation_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_disable_thinking_interleaved", "tab_indented_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_disable_thinking_interleaved", "trailing_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_disable_thinking_interleaved", "whitespace_only_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_disable_thinking_interleaved", "whitespace_trim"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_preserved", "consecutive_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_preserved", "developer_first"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_preserved", "developer_midconversation"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_preserved", "developer_with_tools"): "developer role rejected by the Qwen3.6 template (Jinja raises 'Unexpected message role'); the renderer accepts and emits it, so no byte-parity is possible.",
    ("qwen3_6_preserved", "leading_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_preserved", "mid_conversation_system"): "the Qwen3.6 template rejects a system message that is not first (Jinja raises 'System message must be at the beginning'); the renderer accepts consecutive / mid-conversation system turns.",
    ("qwen3_6_preserved", "tab_indented_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_preserved", "trailing_newline_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_preserved", "whitespace_only_user"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_6_preserved", "whitespace_trim"): "content not trimmed: the Qwen3.6 template applies Jinja `| trim` to message content (dropping leading/trailing whitespace, tabs, and whitespace-only bodies), while the cookbook qwen3_5/qwen3_6 renderer family preserves it — a real train/inference whitespace parity gap.",
    ("qwen3_disable_thinking", "developer_first"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3_disable_thinking", "developer_midconversation"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3_disable_thinking", "developer_with_tools"): "developer role not remapped: the renderer emits a 'developer' header while the Qwen3-8B template renders it as a 'user' turn.",
    ("qwen3_disable_thinking", "empty_system_with_tools"): _QWEN3_EMPTY_SYSTEM_TOOLS_DIVERGENCE,
    ("qwen3_disable_thinking", "leading_newline_user"): "leading/whitespace-only content merges with the Qwen3-8B user-header newline into a single '\\n\\n\\n'-style token in the template, while the renderer keeps the header and body newlines as separate tokens.",
    ("qwen3_disable_thinking", "multipart_assistant_text"): "the Qwen3-8B template drops list (multi-part) message content entirely (it only renders string content), while the renderer joins the text parts.",
    ("qwen3_disable_thinking", "multipart_content_tool_call"): "the Qwen3-8B template drops list (multi-part) message content entirely (it only renders string content), while the renderer joins the text parts.",
    ("qwen3_disable_thinking", "multipart_user_text"): "the Qwen3-8B template drops list (multi-part) message content entirely (it only renders string content), while the renderer joins the text parts.",
    ("qwen3_disable_thinking", "parallel_tool_calls"): "upstream tinker_cookbook Qwen3Renderer emits a separate <|im_start|>user turn per tool result, while the HF template folds consecutive tool results into a single user turn. Real renderer bug; fix pending upstream (RenderContext.next_message + fold in render_message).",
    ("qwen3_disable_thinking", "parallel_tool_results_reversed"): "upstream tinker_cookbook Qwen3Renderer emits a separate <|im_start|>user turn per tool result, while the HF template folds consecutive tool results into a single user turn. Real renderer bug; fix pending upstream (RenderContext.next_message + fold in render_message).",
    ("qwen3_disable_thinking", "tool_only_empty_content"): "upstream tinker_cookbook Qwen3Renderer prepends a newline before <tool_call> even when the assistant turn has empty content, while the HF template guards that separator on content. Real renderer bug; fix pending upstream.",
    ("qwen3_disable_thinking", "whitespace_only_user"): "leading/whitespace-only content merges with the Qwen3-8B user-header newline into a single '\\n\\n\\n'-style token in the template, while the renderer keeps the header and body newlines as separate tokens.",
}

TEXT_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
    # Muse Glimmer's upstream template deliberately ignores assistant
    # ``content`` whenever ``tool_calls`` is truthy. The parser cannot recover
    # bytes the canonical wire format did not emit; tool names/arguments and
    # reasoning still round-trip and are asserted separately.
    ("muse_glimmer", "single_tool_call"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "dangling_tool_call"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "assistant_content_plus_tool_call"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "nested_tool_call_args"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "json_string_tool_args"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "dict_tool_args"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "empty_args_tool_call"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "thinking_tool_call"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
    ("muse_glimmer", "thinking_parallel_tool_calls"): "Muse Glimmer's ATEM template discards narrated assistant content on tool-call turns.",
}

# Empty: the only entries here were Kimi tool-call round-trips, which failed
# solely because the harness fed OpenAI-style opaque ids (``call_weather_1``).
# Kimi's wire format encodes the function NAME *inside* the tool-call id
# (``functions.<name>:<index>``) with no separate name field, so an opaque id
# renders tokens from which the name is literally absent — unrecoverable by any
# parser. The harness now feeds Kimi its native id shape on the round-trip legs
# (``RendererCase.tool_call_id_style="kimi"``), matching what Kimi's own
# generation emits, and every one of those round-trips passes. MiniMax M3's two
# entries below instead record an ambiguity inherent to its untyped XML scalar
# format: the wire bytes cannot distinguish the string "101" from the number 101.
PARSE_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
    ("muse_glimmer", "single_tool_call"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "dangling_tool_call"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "assistant_content_plus_tool_call"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "nested_tool_call_args"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "json_string_tool_args"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "dict_tool_args"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "empty_args_tool_call"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "thinking_tool_call"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("muse_glimmer", "thinking_parallel_tool_calls"): "ATEM omits narrated assistant content whenever tool_calls are present, so that text is not recoverable during parse.",
    ("minimax_m3", "dangling_tool_call"): "MiniMax M3's XML tool-call wire format carries scalar text without schema/type annotations, so the parser cannot distinguish the string '101' from the number 101.",
    ("minimax_m3", "nested_tool_call_args"): "MiniMax M3's XML tool-call wire format carries scalar text without schema/type annotations, so the parser cannot distinguish the string '101' from the number 101.",
}

HISTORICAL_PARSE_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
    ("muse_glimmer", "tool_call_then_answer"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "react_two_round_tool_results"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "parallel_tool_calls"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "parallel_tool_results_reversed"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "tool_result_pending_answer"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "nested_json_tool_result"): "ATEM drops narrated content from historical tool-call turns.",
    ("muse_glimmer", "thinking_tool_then_answer"): "ATEM drops narrated content from historical tool-call turns.",
}

OBSERVATION_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
    ("qwen3", "consecutive_assistant"): "consecutive assistant turns break the observation==generation-prompt invariant for qwen3: the HF template inserts the empty think wrapper on the final assistant whenever it lacks reasoning, so a prefix whose last message is that assistant renders differently from the same turn rendered mid-conversation. Position-dependent by HF template design, same shape as the qwen3_disable_thinking entry below.",
    ("qwen3_disable_thinking", "consecutive_assistant"): "consecutive assistant turns break the observation==generation-prompt invariant for qwen3_disable_thinking: the interior assistant header in the supervised observation differs from a fresh generation prompt.",
}

EXTENSION_EXPECTED_DIVERGENCES: dict[tuple[str, str], str] = {
}
