const $ = selector => document.querySelector(selector);
const form = $('form');
const promptBox = $('textarea');
const send = $('#send');
const thread = $('#thread');
const main = $('main');
const settings = $('#settings');
const temperature = $('#temp');
const limit = $('#limit');
const historyMessages = [];
let config;
let active;

function update() {
    send.disabled = !config || (!active && !promptBox.value.trim());
    send.classList.toggle('stop', !!active);
    send.title = send.ariaLabel = active ? 'Stop generating' : 'Send message';
}

async function connect() {
    try {
        const response = await fetch('/chat/config');
        if (!response.ok) throw new Error();
        config = await response.json();
        $('#model').textContent = config.id + (config.supportsChat ? '' : ' · Single prompt');
        limit.max = config.contextLength;
        $('#status').textContent = 'Local';
        $('#status').classList.add('ready');
        update();
    } catch {
        $('#status').textContent = 'Offline';
        $('#model').textContent = 'Unavailable';
        $('#error').textContent = 'Could not connect to Switchyard. Check the server and reload.';
    }
}

$('#reset').onclick = () => temperature.value = limit.value = '';
$('#apply').onclick = () => {
    if (temperature.reportValidity() && limit.reportValidity()) settings.hidePopover();
};
$('#clear').onclick = () => {
    active?.abort();
    active = null;
    historyMessages.length = 0;
    thread.replaceChildren();
    thread.hidden = true;
    $('#welcome').hidden = $('#ideas').hidden = false;
    $('#error').textContent = promptBox.value = '';
    update();
    promptBox.focus();
};
for (const button of document.querySelectorAll('[data-prompt]')) {
    button.onclick = () => {
        promptBox.value = button.dataset.prompt;
        update();
        promptBox.focus();
    };
}
promptBox.oninput = update;
promptBox.onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!active) form.requestSubmit();
    }
};

function message(role, content) {
    const article = document.createElement('article');
    article.className = role;
    article.textContent = content;
    thread.append(article);
    return article;
}

// Switchyard emits a single data line per event. A network chunk can split
// a UTF-8 character or contain several complete events.
async function stream(body, signal, onText) {
    const response = await fetch('/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body), signal
    });
    if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw new Error(failure?.error?.message || 'Request failed (HTTP ' + response.status + ').');
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '', reason, tokens;
    while (true) {
        const { value, done } = await reader.read();
        if (done) throw new Error('The response stream ended unexpectedly.');
        const lines = (buffer + value).split('\n');
        buffer = lines.pop();
        for (const line of lines) {
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (data === '[DONE]') return { reason, tokens };
            const event = JSON.parse(data);
            if (event.error) throw new Error(event.error.message);
            const choice = event.choices[0];
            if (choice?.delta.content) onText(choice.delta.content);
            if (choice?.finish_reason) reason = choice.finish_reason;
            if (event.usage) tokens = event.usage.completion_tokens;
        }
    }
}

form.onsubmit = async event => {
    event.preventDefault();
    if (active) return active.abort();
    const content = promptBox.value;
    if (!content.trim() || !config) return;
    for (const input of [temperature, limit]) {
        if (!input.validity.valid) {
            settings.showPopover();
            input.reportValidity();
            return;
        }
    }
    const user = { role: 'user', content };
    const body = {
        model: config.id, messages: [...historyMessages, user],
        stream: true, stream_options: { include_usage: true }
    };
    if (temperature.value) body.temperature = temperature.valueAsNumber;
    if (limit.value) body.max_completion_tokens = limit.valueAsNumber;

    const request = active = new AbortController();
    $('#welcome').hidden = $('#ideas').hidden = true;
    thread.hidden = false;
    $('#error').textContent = promptBox.value = '';
    update();
    promptBox.focus();
    const question = message('user', content);
    const reply = message('assistant', 'Generating…');
    const text = document.createTextNode('');
    const note = document.createElement('small');
    main.scrollTop = main.scrollHeight;
    try {
        const result = await stream(body, request.signal, delta => {
            if (!text.length) reply.replaceChildren(text);
            const follow = main.scrollHeight - main.scrollTop - main.clientHeight < 70;
            text.appendData(delta);
            if (follow) main.scrollTop = main.scrollHeight;
        });
        if (request.signal.aborted) return;
        if (config.supportsChat && text.length)
            historyMessages.push(user, { role: 'assistant', content: text.data });
        if (!text.length) reply.textContent = 'No text returned.';
        note.textContent = result.tokens + (result.tokens === 1 ? ' token' : ' tokens') + (result.reason === 'length' ? ' · Limit reached' : '');
    } catch (error) {
        if (request !== active) return;
        if (request.signal.aborted) {
            if (!text.length) reply.textContent = '';
            note.textContent = 'Stopped';
            if (config.supportsChat && text.length)
                historyMessages.push(user, { role: 'assistant', content: text.data });
        } else {
            $('#error').textContent = error.message;
            if (!text.length && !promptBox.value) {
                question.remove();
                reply.remove();
                promptBox.value = content;
            } else {
                reply.replaceChildren(text);
                note.textContent = 'Interrupted · Excluded from history';
            }
        }
    } finally {
        if (request === active) {
            const follow = main.scrollHeight - main.scrollTop - main.clientHeight < 70;
            reply.append(note);
            active = null;
            update();
            if (follow) main.scrollTop = main.scrollHeight;
        }
    }
};
connect();
