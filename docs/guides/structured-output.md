# Generate structured JSON

Use a JSON schema when another program needs to parse the answer. Tell the model what each field means in the prompt. The decoder enforces syntax and allowed values. It cannot tell whether an answer is true.

## Local chat

Save this schema as `city.json`.

```json
{
  "type": "object",
  "properties": {"city": {"type": "string"}},
  "required": ["city"],
  "additionalProperties": false
}
```

```sh
switchyard run Qwen3-0.6B-Q8_0 "Give the capital city of France. Respond with a JSON object with the key city." \
  --json-schema city.json --temperature 0 --max-tokens 36
```

The pinned Qwen3-0.6B and [Granite](../architecture/granite.md) fixtures both returned `{"city":"Paris"}` in a CPU smoke check. For classification, supply an explicit list such as `{"type":"string","enum":["urgent","normal","low"]}`.

## Chat Completions

Send the following body to [`POST /v1/chat/completions`](http-api.md). Replace `local` with your model ID.

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Classify this request as urgent, normal or low. The production database is offline."}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "priority",
      "strict": true,
      "schema": {"type": "string", "enum": ["urgent", "normal", "low"]}
    }
  },
  "max_completion_tokens": 20,
  "temperature": 0
}
```

Parse `choices[0].message.content` as JSON, including the quotes around a string answer. With `stream: true`, concatenate `delta.content` fragments and parse once the stream finishes successfully. The same constraints apply whether `strict` is set or omitted. Use `response_format.type` of `text` for ordinary chat.

## Supported schema

- Every node declares one `type`. Objects need `properties`, all keys listed in `required` and `additionalProperties: false`. Keys are emitted in declaration order.
- Arrays need a single `items` schema and `maxItems` from 1 through 32. `minItems` defaults to zero.
- Scalars can be `string`, `integer`, `number`, `boolean` or `null`. Use a typed `const` or a typed `enum` of up to 128 values. Free numbers use decimal notation. Free strings use whole UTF-8 tokens without control bytes, quotes or backslashes. Constants, enum strings and keys support JSON escapes.
- `title` and `description` are annotations. Constraints such as optional properties, references, regexes, numeric ranges and unions are unsupported. A schema can be at most 32 KiB with at most 12 levels below the root, 4,096 expanded nodes and 8,192 token states.
- Use direct chat with a supported byte-level tokenizer. Disable thinking, active tools, custom stops and other answer formats. For function parameters see [strict tool validation](coder-tools.md).

## Token budgeting

The [compiler](../../src/Switchyard/Chat/OutputSchema.cs) builds a [token graph](../../src/Switchyard/Chat/OutputGrammar.cs) for the model's vocabulary. Each step reserves space for the shortest legal ending, including the end token. Switchyard filters logits before sampling and skips the output projection when only one token fits. All committed tokens count toward usage. A small allowance can force an empty string, short number or short array. A budget too small for any legal answer or an unsupported schema fails before streaming starts.

[Offline tests](../../tests/Switchyard.Tests/OutputSchemaTests.cs) exercise sampled paths, shared enum prefixes, escaped literals, budgets and JSON/SSE equivalence.
