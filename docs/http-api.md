# HTTP API proposal

**Status** — The [CPU host](../README.md#serve-and-observe) implements discovery, text chat, sampling, both token-limit names, stops, JSON, SSE and usage. With the switchable Qwen3 template, it renders the entire conversation and defaults to 256 generated tokens with thinking off. Models without this adapter, including TinyStories, take one raw user message and default to 24 generated tokens. Omitted limits shrink to fit the remaining context. Active tool requests and tool history return `400 unsupported_tools`. The function exchange below is a release goal.

**Effort.** For Qwen3, `reasoning_effort` accepts `none` (default), `minimal`, `low`, `medium`, `high` or `xhigh`. Switchyard maps these to [fractions of the output limit](cli.md#effort). With `"max_completion_tokens": 128` and `"reasoning_effort": "medium"`, the thinking block can use at most 64 tokens. The legacy `enable_thinking` boolean works alone. True permits the model to spend the entire output allowance on thinking. False requests direct answers.

The host removes a leading thinking block before matching text stops and emitting content. Every committed token counts toward `completion_tokens` and the limit. For chat, `usage.completion_tokens_details.reasoning_tokens` includes both generated markers and any forced transition tokens. The empty block supplied by the direct template counts toward the prompt instead. Running out of space inside a block returns empty content with `finish_reason: "length"`. Check that field before treating an answer as complete.

The option name follows [OpenAI Chat Completions](https://developers.openai.com/api/docs/guides/reasoning/). Anthropic's [effort setting](https://platform.claude.com/docs/en/build-with-claude/effort) uses `output_config.effort`. The fractions are specific to Switchyard. The host implements the Chat Completions wire format.

An application should be able to point an OpenAI client at a Switchyard base URL ending in `/v1`, discover a served model, and chat using JSON or streaming. A model with a verified function-calling adapter can also request tools. The client owns conversation history and tool execution. Each request stands alone, including a follow-up after a tool call.

## Public surface

| Request | Result |
| --- | --- |
| `GET /v1/models` | `200` with `{"object":"list","data":[{"id":"example-chat","object":"model","created":1798281600,"owned_by":"switchyard"}]}` for one ready model. |
| `POST /v1/chat/completions` | `200` with one assistant choice as JSON, or a sequence of server-sent events when `stream` is true. |

The model ID names a configured model. The host owns paths, device selection, memory budgets, and placement. The same request works on any backend that supports the selected model. The initial host can expose one model and run one generation at a time. Deployment, network access, and authentication are separate decisions. [Models reference](https://developers.openai.com/api/reference/resources/models/methods/list/) · [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/)

The [service monitor](cli.md#watch-a-service) uses a separate, optional `GET /switchyard/v1/status` endpoint enabled by `--monitor`. Inference works with monitoring disabled.

The host owns [inference controls](inference-options.md). Give an altered target its own model ID and verify each advertised capability again. Verified drafting is transparent to the caller. Reject engine-specific controls in chat requests. Only committed tokens count toward generated usage or enter text decoding, stop matching, and tool-call parsing. A rejected proposal can never trigger a client tool.

## Prompt caching

`serve --prompt-cache 1024` keeps up to 1,024 tokens of the last eligible rendered prompt in RAM, bounded by the model context. The default is off. Keep sending complete messages. A hit saves prefill work and leaves context limits, stop handling, sampling and output budgets unchanged.

- The optional string `prompt_cache_key` restricts reuse to a matching key. Omitted keys share one default namespace. Switching keys replaces the single entry on successful prefill.
- Set `"cache_prompt": false` to bypass lookup and replacement. True permits reuse only when enabled on the host. The `store` option concerns persistent storage and does not control this cache.
- With caching enabled, `usage.prompt_tokens_details.cached_tokens` counts reused positions, including zero on a miss or bypass. `prompt_tokens` and `total_tokens` include cached positions. Streaming requests receive the same fields in the final usage chunk with `stream_options.include_usage`.
- The snapshot contains matching token IDs, their KV state and the final activation of a fully retained prompt. Generated answers and random state stay private to the request. A completed prefill can remain cached after a disconnect during decoding.

Enable this feature only for trusted callers. Keys are client-supplied and provide no access control. Latency and hit counts can reveal whether a prefix was recently used. Restarting the host clears the entry.

## Text chat

```json
{
  "model": "example-chat",
  "messages": [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": [{"type": "text", "text": "What is a cache?"}]}
  ],
  "temperature": 0,
  "max_completion_tokens": 64,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

- Require `model` and a nonempty `messages` array. Qwen3 accepts one optional leading `system` or `developer` instruction, followed by alternating `user` and `assistant` messages ending with a user. Developer maps to system. Accept strings and ordered arrays of text parts. Preserve whitespace and render the model's template once. Prior assistant messages contribute only the answer after any closing `</think>`. Reject embedded Qwen role and end markers. The caller supplies prior turns on each request.
- Accept a positive integer `max_completion_tokens` or the legacy `max_tokens`. Reject requests supplying both. Count the rendered prompt, including tool schemas, against the effective context. Reject explicit limits that cannot fit. If omitted, use the smaller of the configured output default and remaining context. Reject a prompt that leaves no output space.
- For greedy tests use `temperature: 0`. Accept `temperature` from 0 to 2, `top_p` in (0, 1], and a signed 32-bit `seed`. Switchyard extensions `top_k`, `min_p`, `rng` and `repetition_penalty` use the [CLI ranges and profiles](cli.md#sampling). Direct chat defaults to temperature 0.7, top-p 0.8 and top-k 20. Thinking uses 0.6, 0.95 and 20. Raw completion defaults to greedy.
- Accept `stop` as one nonempty string or a list of up to four. Withhold possible stop prefixes across token boundaries so the matched sequence never appears in the output.
- Accept `n: 1` and `store: false`. Treat null optional settings as omitted. Reject unsupported generation controls explicitly. Responses API, Anthropic Messages, multimodal input, and persistent conversation storage are separate extensions.

## Function calling

Enable functions per model when its adapter can render function definitions, parse generated calls, and render the history containing their results. Test those capabilities with the actual template and weights. Record verified features per served model. Treat model discovery as a list of IDs. A request for an unsupported feature returns a structured error before generation.

1. **Offer.** Accept `tools` entries of type `function` with a unique name, optional description, and JSON Schema parameters. `tool_choice` defaults to `auto` with tools and `none` otherwise. In `auto` the model may answer normally. In `none` withhold function definitions and emit no calls for that turn. A text-only model rejects requests for active tools or tool history with `400 unsupported_tools`.
2. **Call.** Parse the model's native output in its adapter, including delimiters split across tokens. Validate the name against the offered functions and parse the arguments as a JSON object before exposing a call. Give each call a unique ID. In JSON return `message.tool_calls` and `finish_reason: "tool_calls"`. Arguments on the wire are a JSON **string**.
3. **Execute.** The client waits for a successful `tool_calls` finish, checks the arguments against its schema and permissions, executes the function, then resubmits the history including the assistant message and a `tool` message per call. Each result carries text and a `tool_call_id`. Reject duplicate, missing, or unmatched results. A tool-only assistant message may have null or omitted content.
4. **Continue.** Render the history, including tool results, into the next prompt. The model may answer or request another call. The message history carries all state needed to continue.

For example, the client offers a lookup function with the following request.

```json
{
  "model": "example-chat",
  "messages": [{"role": "user", "content": "Look up the color."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "lookup",
      "parameters": {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"]
      }
    }
  }],
  "tool_choice": "auto"
}
```

If the model requests `lookup`, the client runs it and appends the assistant call and tool result to the original history. The next request can include the same tool definitions.

```json
[
  {
    "role": "assistant",
    "content": null,
    "tool_calls": [
      {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"key\":\"color\"}"}}
    ]
  },
  {"role": "tool", "tool_call_id": "call_1", "content": "blue"}
]
```

Support one call per turn as the minimum. Preserve distinct IDs and ordering when a model supports multiple calls. Limit each turn to one call when `parallel_tool_calls: false`. Accept `tool_choice: "required"`, named choices, or strict schemas only when the adapter can enforce them. Reject unsupported guarantees before generation. [Function calling reference](https://developers.openai.com/api/docs/guides/function-calling?api-mode=chat)

## Response and failure semantics

Use a stable `id`, `created`, `model` and choice index `0` throughout the response. Usage counts the rendered input once and committed output tokens, including tool tokens. Report `prompt_tokens`, `completion_tokens` and `total_tokens`.

- **JSON** — Default to `stream: false`. Return `object: "chat.completion"` with `choices[0].message`, `finish_reason` and top-level `usage`.
- **Streaming** — Send `text/event-stream` events as `data: <JSON>` followed by a blank line. Use `object: "chat.completion.chunk"`, start with the assistant role, and emit `delta.content` as complete UTF-8 text becomes available. Emit validated calls in `delta.tool_calls` with a zero-based call index, ID, type, name, and arguments.
- **Call validation** — Buffer all calls for the turn until the full set passes validation. Keep native call delimiters and arguments out of `content`. If the output limit interrupts a call, discard the entire set and finish with `length`. Malformed generated arguments, an unoffered name, or too many calls fail the turn with `invalid_tool_call`. Neither case exposes executable calls.
- **Completion** — Finish with `stop` for EOS or a stop sequence, `length` for the output limit, or `tool_calls` for complete calls. With `stream_options.include_usage: true`, send a final usage chunk with `choices: []`. End successful streams with `data: [DONE]` and a blank line.
- **Errors before streaming** — Return an `error` object containing `message`, `type`, `param` and `code`. Use `400` for malformed input, context overflow, invalid history, or unsupported options, `404 model_not_found` for an unknown model, `429` for a busy generation slot, and `500` for invalid model output or internal failures.
- **Errors after headers** — When possible, send one `data:` event with the same JSON error envelope and close the stream without a successful finish or `[DONE]`. Cancel generation on disconnect and release request state. Discard incomplete calls.

## Acceptance tests

Run the same tests with each applicable execution backend. Use raw HTTP to verify framing and a stock OpenAI SDK to check client behavior. [Pi](https://docs.earendil.com/pi/latest/models) is an additional interoperability check.

| Case | Evidence |
| --- | --- |
| Discovery and chat | Use a listed ID. Complete two turns with full history. Compare greedy JSON and reassembled stream output and usage. Exercise Unicode, a cross-token stop, and the output limit. |
| Functions | Test both response modes with a client-owned lookup returning a fresh value absent from the prompt. Verify the ID, decoded arguments, returned result, and final answer. Check ordinary text under `auto` and `none`. With multiple calls, test out-of-order results and a truncated second call. |
| Failure and recovery | Cover unsupported tools, invalid history, malformed or truncated model calls, overflow, unknown model, busy slot, and disconnect during prefill and decode. The next request starts cleanly. |
| Pi | Configure `openai-completions` with the served ID and limits. Check plain chat with `--no-tools` and a read-only file lookup with `--tools read` on a tool-capable model. [Pi configuration](https://docs.earendil.com/pi/latest/models-configuration) |

The OpenAI JavaScript SDK 7.82.1 and Pi 1.12.0 were checked against a temporary fixture server. The SDK parsed discovery, JSON, SSE usage, and a function exchange. It surfaced `404 model_not_found`, `400 unsupported_tools`, and both JSON and streaming `invalid_tool_call` errors. Pi sent text parts, `store: false` and a request for streamed usage, then completed a streamed read call and returned its result by ID. Repeat these checks against Switchyard before claiming support.

The same SDK passed discovery, one-message JSON and streaming completions, matching usage, and the unsupported-tools error against the actual TinyStories service. Against Qwen3-0.6B Q8_0 it also passed a two-turn history with developer instructions and text parts, seeded JSON and SSE equivalence, visible stops, hidden reasoning and invalid options. These are protocol checks. Model answer quality is measured [separately](qwen-quality.md).

Pi 1.12.0 streamed a text reply against the same Qwen3 host using `openai-completions`, the `/v1` base URL, the served model ID, a 40,960-token context and a 64-token output cap. This check used `--no-tools --no-session`. The real-model function exchange remains pending.
