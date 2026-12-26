const assert = require('node:assert/strict');
const http = require('node:http');
const vscode = require('vscode');
const { SepalithProvider } = require('../dist/extension.js');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(check) {
  const end = Date.now() + 10000;
  while (!check()) { if (Date.now() > end) throw Error('Timed out'); await delay(25); }
}
exports.run = async function () {
  let mode = 'ok', count = 0, pending = [], lastReal = null;
  let answer = 'answer <- sum(values)';
  const warmups = [];
  const server = http.createServer((req, res) => {
    // Avoid keep-alive socket reuse after aborted fetch() calls, which can
    // stall undici's default 300s headers timeout on older VS Code Electron builds.
    res.setHeader('Connection', 'close');
    if (req.url === '/health') { res.end('{}'); return; }
    let body = '';
    req.on('data', chunk => body += chunk);
    req.on('end', () => {
      const parsed = JSON.parse(body);
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/tokenize') {
        // fake tokenizer: one ID per character, never a control or BOS/EOS ID
        res.end(JSON.stringify({ tokens: [...parsed.content].map(ch => 300 + ch.codePointAt(0)) }));
        return;
      }
      const respond = () => {
        if (res.writableEnded || req.destroyed) return;
        const content = answer === '[NO_EDIT]' ? '[NO_EDIT]\n>>>>>>> UPDATED' : `${answer}\n>>>>>>> UPDATED`;
        res.end(JSON.stringify({ content, tokens: [answer === '[NO_EDIT]' ? 80 : 400, 401, 1], stop_type: 'eos', tokens_evaluated: parsed.prompt.length, truncated: false }));
      };
      if (parsed.prompt.length === 1) { respond(); return; } // readiness probe
      if (parsed.n_predict === 0) { warmups.push(parsed); respond(); return; }
      count++; lastReal = parsed;
      if (mode === 'hold') pending.push(respond);
      else if (mode === 'error') { res.writeHead(503); res.end('unavailable'); }
      else respond();
    });
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const config = vscode.workspace.getConfiguration('sepalith');
    for (const [key, value] of Object.entries({ autoStart: false, debounceMs: 0, warmup: false, port: server.address().port }))
      await config.update(key, value, vscode.ConfigurationTarget.Global);
    await vscode.extensions.getExtension('sepalith-dev.vscode-sepalith').activate();
    await vscode.commands.executeCommand('sepalith.startServer');
    const doc = await vscode.workspace.openTextDocument({ language: 'r', content: '# A deterministic editor integration fixture\nvalues <- c(1, 2, 3)\nanswer <- ' });
    const editor = await vscode.window.showTextDocument(doc);
    const position = doc.lineAt(2).range.end;
    editor.selection = new vscode.Selection(position, position);
    const provider = new SepalithProvider();
    const context = { triggerKind: vscode.InlineCompletionTriggerKind.Invoke };
    const request = (token = new vscode.CancellationTokenSource().token) => provider.provideInlineCompletionItems(doc, position, context, token);

    const items = await request();
    assert.equal(items.length, 1);
    assert.equal(items[0].insertText, 'sum(values)', 'the region replacement is shown as an insertion at the cursor');
    assert.ok(items[0].range.start.isEqual(position) && items[0].range.end.isEqual(position));
    assert.ok(lastReal.prompt[0] === 0 && lastReal.n_predict === 1024 && lastReal.cache_prompt === true, 'token-ID request with manual BOS and the gate cap');
    const before = count;
    assert.deepEqual(await request(), items);
    assert.equal(count, before, 'unchanged request should use cache');
    console.log('PASS provider insertion and cache');

    provider.invalidate(); answer = '[NO_EDIT]';
    assert.deepEqual(await request(), [], '[NO_EDIT] is no suggestion, never ghost text');
    answer = 'answer <- sum(values)';
    console.log('PASS [NO_EDIT] shows nothing');

    provider.invalidate(); mode = 'hold';
    const cancel = new vscode.CancellationTokenSource();
    const cancelled = request(cancel.token);
    await until(() => pending.length === 1); cancel.cancel();
    assert.deepEqual(await cancelled, []); pending.shift()(); cancel.dispose();
    mode = 'ok'; assert.equal((await request()).length, 1);
    console.log('PASS cancellation and same-prompt retry');

    provider.invalidate(); mode = 'hold';
    const stale = request(); await until(() => pending.length === 1);
    await editor.edit(edit => edit.insert(doc.lineAt(0).range.end, ' changed'));
    pending.shift()(); assert.deepEqual(await stale, []);
    console.log('PASS response rejected after document edit');

    provider.invalidate(); mode = 'error'; assert.deepEqual(await request(), []);
    mode = 'ok'; await delay(100); assert.equal((await request()).length, 1);
    console.log('PASS server error and retry');

    // Exercise the registered provider and VS Code's actual accept/undo commands.
    editor.selection = new vscode.Selection(position, position);
    const original = doc.getText(); const initialCount = count;
    await vscode.commands.executeCommand('editor.action.inlineSuggest.trigger');
    await until(() => count > initialCount); await delay(500);
    const accepted = SepalithProvider.accepted;
    await config.update('debounceMs', 200, vscode.ConfigurationTarget.Global);
    await vscode.commands.executeCommand('editor.action.inlineSuggest.commit');
    await until(() => doc.getText() !== original);
    await delay(400);
    assert.equal(SepalithProvider.accepted, accepted + 1);
    assert.equal(count, initialCount + 1, 'accept must not schedule another suggestion');
    await config.update('debounceMs', 0, vscode.ConfigurationTarget.Global);
    const beforeManual = count;
    await vscode.commands.executeCommand('sepalith.suggest');
    await until(() => count > beforeManual);
    await vscode.commands.executeCommand('editor.action.inlineSuggest.hide');
    assert.equal(doc.lineAt(2).text, 'answer <- sum(values)');
    await vscode.commands.executeCommand('undo');
    await until(() => doc.getText() === original);
    console.log('PASS actual inline accept and undo');

    mode = 'hold';
    void vscode.commands.executeCommand('editor.action.inlineSuggest.trigger');
    // The prior result can be cached; change the document to require a new request.
    await editor.edit(edit => edit.insert(doc.lineAt(0).range.end, ' switch'));
    void vscode.commands.executeCommand('editor.action.inlineSuggest.trigger');
    await until(() => pending.length > 0);
    const other = await vscode.workspace.openTextDocument({ language: 'r', content: '# Another file must not receive an old suggestion\nother <- 1\n' });
    await vscode.window.showTextDocument(other);
    for (const respond of pending.splice(0)) respond();
    await delay(250);
    await vscode.commands.executeCommand('editor.action.inlineSuggest.commit');
    assert.equal(other.getText(), '# Another file must not receive an old suggestion\nother <- 1\n');
    console.log('PASS file switch discards pending suggestion');
    // a substitution is not ghost text: it is previewed and applied with sepalith.acceptEdit
    const subDoc = await vscode.workspace.openTextDocument({ language: 'r', content: '# Substitution preview fixture for edits\nvalues <- c(1, 2, 3)\nanswer <- sum(values)\n' });
    const subEditor = await vscode.window.showTextDocument(subDoc);
    const mid = new vscode.Position(2, 4);
    subEditor.selection = new vscode.Selection(mid, mid);
    mode = 'ok'; answer = 'answer <- mean(values)';
    const previewProvider = new SepalithProvider();
    assert.deepEqual(await previewProvider.provideInlineCompletionItems(subDoc, mid, context, new vscode.CancellationTokenSource().token), []);
    await vscode.commands.executeCommand('sepalith.acceptEdit');
    await until(() => subDoc.lineAt(2).text === 'answer <- mean(values)');
    answer = 'answer <- sum(values)';
    console.log('PASS substitution preview and accept');
    await vscode.commands.executeCommand('sepalith.stopServer');
    assert.equal((await fetch(`http://127.0.0.1:${server.address().port}/health`)).status, 200);
    console.log('PASS stop preserves external server');
    mode = 'ok'; answer = 'other <- 1 + 1';
    await vscode.commands.executeCommand('sepalith.startServer');
    const restarted = new SepalithProvider();
    const result = await restarted.provideInlineCompletionItems(other, other.lineAt(1).range.end, context, new vscode.CancellationTokenSource().token);
    assert.equal(result.length, 1);
    assert.equal(result[0].insertText, ' + 1');
    console.log('PASS extension reconnects after stop');

    // Prefill warm-up: a burst of edits sends one warm-up whose body is the next real request with zero generation.
    await config.update('warmup', true, vscode.ConfigurationTarget.Global);
    const warmDoc = await vscode.workspace.openTextDocument({ language: 'r', content: '# Warm-up fixture for the prompt cache\nvalues <- c(4, 5, 6)\ntotal <- ' });
    const warmEditor = await vscode.window.showTextDocument(warmDoc);
    await until(() => warmups.length > 0); await delay(400);
    const afterOpen = warmups.length;
    for (const ch of 'sum(') {
      const end = warmDoc.lineAt(2).range.end;
      await warmEditor.edit(edit => edit.insert(end, ch));
      warmEditor.selection = new vscode.Selection(warmDoc.lineAt(2).range.end, warmDoc.lineAt(2).range.end);
    }
    await until(() => warmups.length > afterOpen); await delay(400);
    assert.equal(warmups.length, afterOpen + 1, 'edit burst is debounced into one warm-up');
    const cursor = warmEditor.selection.active;
    answer = 'total <- sum(values)';
    assert.equal((await restarted.provideInlineCompletionItems(warmDoc, cursor, context, new vscode.CancellationTokenSource().token)).length, 1);
    const warm = warmups[warmups.length - 1];
    assert.deepEqual(warm.prompt, lastReal.prompt, 'warm-up prompt IDs equal the real request prompt IDs');
    assert.equal(warm.n_predict, 0); assert.ok(lastReal.n_predict > 0);
    assert.deepEqual({ ...warm, n_predict: lastReal.n_predict }, lastReal, 'same body apart from generation');
    console.log('PASS warm-up debounced and matches the real request');
    await config.update('warmup', false, vscode.ConfigurationTarget.Global);
    const beforeDisabled = warmups.length;
    await warmEditor.edit(edit => edit.insert(warmDoc.lineAt(2).range.end, 'values)'));
    await delay(600);
    assert.equal(warmups.length, beforeDisabled, 'disabled setting sends no warm-up');
    console.log('PASS warm-up disabled by setting');
  } finally {
    for (const respond of pending) respond();
    server.closeAllConnections(); await new Promise(resolve => server.close(resolve));

  }
};
