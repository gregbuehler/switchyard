# Calling tools with Qwen3-Coder

Use the standard [Chat Completions API](http-api.md#function-calling). Switchyard translates function definitions, calls and results between the OpenAI wire format and Qwen3-Coder's native tags. The client chooses which actions to authorize and executes them.

## Try a complete exchange

Run a [supported Coder GGUF](../benchmarks/methodology.md#reference-artifacts) with its original chat template. Check for **tools True** in the inspection output. A direct chat template without the native tool instructions remains text-only.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
switchyard inspect "$model"
switchyard serve "$model" --model-id coder
```

This Python example uses the standard library. The only action it permits is a single lookup of a fixed key in memory. It sends the original assistant message back with the result, then disables new calls on the final turn.

```python
import json
from urllib.request import Request, urlopen

messages = [{"role": "user", "content": 'Call lookup with key "color". Then return only the value.'}]
tool = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a value for the supplied key.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
}

def ask(choice):
    body = dict(model="coder", messages=messages, tools=[tool], tool_choice=choice,
                parallel_tool_calls=False, temperature=0, max_completion_tokens=120)
    request = Request("http://127.0.0.1:8080/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request) as response:
        return json.load(response)["choices"][0]

first = ask("auto")
if first["finish_reason"] != "tool_calls":
    raise RuntimeError("The model did not request a tool")
assistant = first["message"]
call, = assistant["tool_calls"]
fn = call["function"]
if fn["name"] != "lookup" or json.loads(fn["arguments"]) != {"key": "color"}:
    raise RuntimeError("Action not allowed")
messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": "amber"}])
print(ask("none")["message"]["content"])
```

The expected final answer is **amber**. With `auto` the model may also answer directly. A coding agent should apply its own workspace, command and permission checks before it executes any action.

## What the adapter handles

- **Prompt rendering** recognizes the [published Coder template](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/tokenizer_config.json) and the [Unsloth Coder variant](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf). The adapter reads fixed instructions and formatting markers from GGUF metadata without running Jinja. A supplied system or developer message replaces the fallback system text.
- **Arguments** use the declared parameter types. String values retain numeric-looking text, indentation and line breaks. Arrays and objects use JSON. Numbers, booleans and null are converted to JSON scalars. Declare types explicitly to avoid ambiguity. Reserved delimiters such as `</parameter>` cannot appear inside an argument.
- **Validation** checks offered names, duplicate keys and [supported schema constraints](../../src/Switchyard/Chat/ToolArguments.cs) on every call. The client still authorizes each action.
- **Streaming** can deliver ordinary text before a call. The adapter buffers all calls until the whole set is valid. Wait for `finish_reason` equal to `tool_calls` and a successful stream ending before acting. An invalid set raises `invalid_tool_call`. A token limit inside a call yields `length` and no executable calls. A disconnected stream may contain only partial text.
- **Multiple calls** have distinct IDs. Return exactly one result per call. Switchyard pairs results by ID and renders them in call order. Set `parallel_tool_calls` to false to reject a second call.

The Unsloth variant lists required names and string enum values in backticks. It renders nested schema objects as JSON and prior structured arguments using Python-style lists and dictionaries. These differences stay inside the prompt. Clients always send and receive OpenAI function arguments as JSON strings. Switchyard never evaluates Python literals. Even though this template omits top-level `additionalProperties` from the prompt, the validator still enforces it.

## Strict function parameters

Set `tools[].function.strict` to true to require a fully supported parameter schema. Switchyard checks each active definition before generation. An unsupported schema returns HTTP 400 with `unsupported_option` on `tools`, even for a streaming request.

- The root must be an object. Every object needs `properties`, an explicit `required` array listing every property, and `additionalProperties: false`.
- Each field takes one type. Arrays need `items` and `maxItems` between 1 and 32. An optional `minItems` can range from zero to that maximum.
- Scalars support `string`, `integer`, `number`, `boolean` and `null`, with an optional typed `enum` or `const`. Unsupported constraints such as `minimum` and `pattern` cause request rejection. The [schema compiler](../../src/Switchyard/Chat/OutputSchema.cs) also limits size, depth and expansion.

Strict mode validates the model's **complete parsed calls before publication**. The model generates its native syntax freely. A malformed or out-of-schema call fails the entire set with `invalid_tool_call`. Without strict mode, Switchyard accepts additional schema keywords and validates the constraints it understands. Validate any remaining constraints in the client.

## Regression checks

[Offline tests](../../tests/Switchyard.Tests/CoderToolTests.cs) exercise deterministic GGUF output through local sessions, JSON and SSE. The [reference prompt test](../../tests/Switchyard.Tests/CoderTests.cs) compares the exact UTF-8 prompt against an independently rendered Jinja reference when the pinned file is available.

```sh
SWITCHYARD_CODER_GGUF="$model" dotnet test -c Release --filter 'FullyQualifiedName~CoderTool|FullyQualifiedName~StrictToolTests'
```

The [Unsloth reference tests](../../tests/Switchyard.Tests/UnslothCoderToolTests.cs) need only the GGUF header, including the tensor directory. The pinned UD-Q4_K_XL file fits that directory in its first 8 MiB. The tests compare four UTF-8 prompt hashes against independent Jinja renders with active tools, a custom system, history without active tools, and ordinary chat. These checks exercise template compatibility independently of weight format and generation quality.

```sh
SWITCHYARD_UNSLOTH_CODER_GGUF=models/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf \
  dotnet test -c Release --filter 'FullyQualifiedName~UnslothCoderToolTests'
```

## Pi CLI check

With the service above running, use Pi 1.12.0 on the client and run the [opt-in acceptance test](../../tests/pi_coder.py) from the repository root. Use `--pi /path/to/pi` or `--port N` to change the executable or loopback port.

```sh
python3 tests/pi_coder.py --model coder
```

The test uses a temporary Pi configuration and a single C# file. It permits only reads and edits of that fixture. It requires one read, one exact operator change, a second read and a normal final stop. It never executes generated code.

With Qwen3-Coder 30B Q4_K_M on Windows CPU, eight threads, Q8 activations and a 256 MiB prompt cache, the scripted task passed twice in 44.6 and 44.5 seconds. Earlier exploratory prompts produced an extra edit or a malformed follow-up. A correct file alone is insufficient evidence of a successful tool loop.
