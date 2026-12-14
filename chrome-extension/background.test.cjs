const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function harness(savedEnabled = false) {
  let listener;
  let alarmListener;
  let debuggerEvent;
  let debuggerDetach;
  let tabRemoved;
  let tabUpdated;
  let failCommand;
  let postData;
  const debuggerCalls = [];
  const local = {enabled: savedEnabled};
  const session = {ownedTabs: []};
  const tabs = new Map([[3, {id: 3, url: 'https://private.example', windowId: 1, groupId: -1}]]);
  const createCalls = [];
  const windowFocusCalls = [];
  const captureCalls = [];
  let onCapture;
  const sockets = [];
  const timers = [];
  let now = 0;
  const groups = new Map();
  let nextGroupId = 10;
  let nextId = 4;
  class Socket {
    static OPEN = 1;
    static CLOSING = 2;
    constructor() { this.readyState = 1; this.authenticated = false; this.handlers = {}; sockets.push(this); }
    addEventListener(name, fn) { this.handlers[name] = fn; }
    send() {}
    close() { this.readyState = 3; this.handlers.close?.(); }
    receive(message) { this.handlers.message?.({data: JSON.stringify(message)}); }
  }
  const chrome = {
    storage: {
      local: {get: async () => ({...local}), set: async v => Object.assign(local, v)},
      session: {get: async () => ({...session}), set: async v => Object.assign(session, v)},
    },
    tabs: {
      onUpdated: {addListener(fn) { tabUpdated = fn; }},
      onRemoved: {addListener(fn) { tabRemoved = fn; }},
      async get(id) { if (!tabs.has(id)) throw Error('missing tab'); return tabs.get(id); },
      async query({active, windowId}) { return [...tabs.values()].filter(tab => tab.active === active && tab.windowId === windowId); },
      async create(options) {
        createCalls.push(options);
        if (options.active) for (const other of tabs.values()) other.active = false;
        const tab = {id: nextId++, url: options.url, windowId: 1, groupId: -1, active: options.active};
        tabs.set(tab.id, tab);
        return tab;
      },
      async group({tabIds, groupId}) {
        const id = groupId ?? nextGroupId++;
        const group = groups.get(id) ?? {id, windowId: tabs.get(tabIds[0]).windowId, title: '', color: 'grey'};
        groups.set(id, group);
        for (const tabId of tabIds) tabs.get(tabId).groupId = id;
        return id;
      },
      async remove(id) { tabs.delete(id); await tabRemoved(id); },
      async update(id, {url}) { tabs.get(id).url = url; tabUpdated(id, {url}); },
      async captureVisibleTab(windowId, options) { captureCalls.push({windowId, options}); onCapture?.(); return 'data:image/png;base64,aGVsbG8='; },
    },
    debugger: {
      onEvent: {addListener(fn) { debuggerEvent = fn; }},
      onDetach: {addListener(fn) { debuggerDetach = fn; }},
      async attach({tabId}, version) { debuggerCalls.push(['attach', tabId, version]); },
      async sendCommand({tabId}, method, params) {
        debuggerCalls.push([method, tabId]);
        if (method === failCommand) throw Error('debugger command failed');
        if (method === 'Network.getRequestPostData') return {postData};
        if (method === 'Network.getResponseBody') {
          assert.equal(params.requestId, 'req');
          return {body: 'a'.repeat(17000), base64Encoded: false};
        }
      },
      async detach({tabId}) { debuggerCalls.push(['detach', tabId]); },
    },
    windows: {async update(id, options) { windowFocusCalls.push({id, ...options}); }},
    tabGroups: {
      TAB_GROUP_ID_NONE: -1,
      async get(id) { if (!groups.has(id)) throw Error('missing group'); return groups.get(id); },
      async update(id, props) { Object.assign(groups.get(id), props); return groups.get(id); },
    },
    scripting: {async executeScript() { return [{result: {title: 'example'}}]; }},
    alarms: {create() {}, onAlarm: {addListener(fn) { alarmListener = fn; }}}, 
    runtime: {onMessage: {addListener(fn) { listener = fn; }}},
  };
  const context = vm.createContext({chrome, WebSocket: Socket, URL, Date: {now: () => now}, setTimeout: (fn, delay) => { timers.push({fn, delay}); return timers.length; }, clearTimeout() {}, console});
  vm.runInContext(fs.readFileSync(__dirname + '/background.js', 'utf8') + '\nthis.testHandle = handle; this.testReady = ready; this.testPageAction = pageAction;', context);
  const send = message => new Promise(resolve => listener(message, {}, resolve));
  return {context, send, sockets, local, tabs, debuggerCalls,
    emit: (id, method, params) => debuggerEvent({tabId: id}, method, params),
    externalDetach: id => debuggerDetach({tabId: id}, 'canceled_by_user'),
    removeTab: id => chrome.tabs.remove(id),
    updateTab: (id, url) => chrome.tabs.update(id, {url}),
    failCommand: method => { failCommand = method; },
    setPostData: value => { postData = value; }, createCalls, windowFocusCalls, captureCalls, setOnCapture: fn => { onCapture = fn; }, groups, timers, alarm: () => alarmListener({name: 'bridge-check'}), advance: ms => { now += ms; }};
}

test('manifest grants Chrome screenshot and debugger permissions', () => {
  const manifest = JSON.parse(fs.readFileSync(__dirname + '/manifest.json', 'utf8'));
  assert(manifest.host_permissions.includes('<all_urls>'));
  assert(manifest.permissions.includes('debugger'));
});

test('disabled by default; enable connects, disable closes and blocks all commands', async () => {
  const h = harness();
  await h.context.testReady;
  await Promise.resolve();
  assert.equal(h.sockets.length, 1);
  assert.equal((await h.send({action: 'status'})).enabled, false);
  await assert.rejects(h.context.testHandle({action: 'open', url: 'https://example.org'}), /disabled/i);
  await h.send({action: 'setEnabled', enabled: true});
  assert.equal(h.sockets.length, 1);
  const opened = await h.context.testHandle({action: 'open', url: 'https://example.org'});
  assert.equal(opened.tab_id, 4);
  await assert.rejects(h.context.testHandle({action: 'snapshot', tab_id: 3}), /access denied/i);
  await h.send({action: 'setEnabled', enabled: false});
  assert.equal(h.sockets[0].readyState, 1);
  assert.equal(h.local.enabled, false);
  await assert.rejects(h.context.testHandle({action: 'snapshot', tab_id: 4}), /disabled/i);
  await assert.rejects(h.context.testHandle({action: 'open', url: 'https://example.org'}), /disabled/i);
  assert.equal(h.sockets.length, 1);
});

test('open creates a background tab without selecting it', async () => {
  const h = harness(true);
  await h.context.testReady;
  await h.context.testHandle({action: 'open', url: 'https://example.org'});
  assert.equal(h.createCalls.length, 1);
  assert.equal(h.createCalls[0].active, false);
  assert.equal(h.windowFocusCalls.length, 0);
});

test('open with focus selects the tab and brings its window forward', async () => {
  const h = harness(true);
  await h.context.testReady;
  const opened = await h.context.testHandle({action: 'open', url: 'https://example.org', focus: true});
  assert.equal(h.createCalls.length, 1);
  assert.equal(h.createCalls[0].active, true);
  assert.deepEqual(h.windowFocusCalls, [{id: h.tabs.get(opened.tab_id).windowId, focused: true}]);
});

test('new tabs join a green Agent group without grouping pre-existing tabs', async () => {
  const h = harness(true);
  await h.context.testReady;
  const first = await h.context.testHandle({action: 'open', url: 'https://example.org'});
  const second = await h.context.testHandle({action: 'open', url: 'https://www.wikipedia.org/'});
  assert.equal(h.tabs.get(3).groupId, -1);
  assert.notEqual(h.tabs.get(first.tab_id).groupId, -1);
  assert.equal(h.tabs.get(first.tab_id).groupId, h.tabs.get(second.tab_id).groupId);
  assert.equal(h.groups.size, 1);
  assert.equal(h.groups.get(h.tabs.get(first.tab_id).groupId).title, 'Agent');
  assert.equal(h.groups.get(h.tabs.get(first.tab_id).groupId).color, 'green');
  const snapshot = await h.context.testHandle({action: 'snapshot', tab_id: first.tab_id});
  assert.equal(snapshot.group.title, 'Agent');
  assert.equal(snapshot.group.color, 'green');
  assert.equal(snapshot.group.id, h.tabs.get(first.tab_id).groupId);
});

test('screenshot captures only an active owned tab without switching focus', async () => {
  const h = harness(true);
  await h.context.testReady;
  const background = await h.context.testHandle({action: 'open', url: 'https://example.org'});
  await assert.rejects(h.context.testHandle({action: 'screenshot', tab_id: 3}), /access denied/i);
  await assert.rejects(h.context.testHandle({action: 'screenshot', tab_id: background.tab_id}), /active tab/i);
  assert.equal(h.captureCalls.length, 0);
  const active = await h.context.testHandle({action: 'open', url: 'https://example.org', focus: true});
  const image = await h.context.testHandle({action: 'screenshot', tab_id: active.tab_id});
  assert.equal(image.tab_id, active.tab_id);
  assert.equal(image.url, 'https://example.org/');
  assert.equal(image.image, 'data:image/png;base64,aGVsbG8=');
  assert.equal(h.captureCalls.length, 1);
  assert.equal(h.captureCalls[0].windowId, 1);
  assert.equal(h.captureCalls[0].options.format, 'png');
  assert.equal(h.windowFocusCalls.length, 1, 'screenshot must not focus the window');
  await h.send({action: 'setEnabled', enabled: false});
  await assert.rejects(h.context.testHandle({action: 'screenshot', tab_id: active.tab_id}), /disabled/i);
  assert.equal(h.captureCalls.length, 1);
});

test('screenshot discards image if active tab changes during capture', async () => {
  const h = harness(true);
  await h.context.testReady;
  const tab = await h.context.testHandle({action: 'open', url: 'https://example.org', focus: true});
  h.setOnCapture(() => { h.tabs.get(tab.tab_id).active = false; h.tabs.get(3).active = true; });
  await assert.rejects(h.context.testHandle({action: 'screenshot', tab_id: tab.tab_id}), /changed during screenshot/i);
});

test('snapshot includes all rendered text and links, without returning HTML', () => {
  const h = harness(true);
  const text = 'a'.repeat(25000) + 'END';
  const anchors = Array.from({length: 130}, (_, i) => ({innerText: `link ${i}`, href: `https://example.org/${i}`}));
  h.context.document = {title: 'Long page', body: {innerText: text}, querySelectorAll: () => anchors};
  const result = h.context.testPageAction('snapshot');
  assert.equal(result.title, 'Long page');
  assert.equal(result.text, text);
  assert.equal(result.links.length, 130);
  assert.equal(result.links[129].href, 'https://example.org/129');
  assert.equal('html' in result, false);
});

test('closing one agent session closes only its tabs', async () => {
  const h = harness(true);
  await h.context.testReady;
  const one = await h.context.testHandle({action: 'open', url: 'https://example.org', owner: 'agent-one'});
  const two = await h.context.testHandle({action: 'open', url: 'https://example.org', owner: 'agent-two'});
  await h.send({action: 'setEnabled', enabled: false});
  await h.context.testHandle({action: 'close_owner', owner: 'agent-one'});
  assert.equal(h.tabs.has(one.tab_id), false);
  assert.equal(h.tabs.has(two.tab_id), true);
  assert.equal(h.tabs.has(3), true);
  await h.send({action: 'setEnabled', enabled: true});
  await assert.rejects(h.context.testHandle({action: 'snapshot', tab_id: one.tab_id}), /access denied/);
});

test('off switch keeps status connection and refuses action frames', async () => {
  const h = harness(false);
  await h.context.testReady;
  await Promise.resolve();
  assert.equal(h.sockets.length, 1);
  assert.equal((await h.send({action: 'status'})).enabled, false);
  h.sockets[0].receive({connected: true});
  h.sockets[0].receive({action: 'open', url: 'https://example.org'});
  await Promise.resolve();
  assert.equal(h.tabs.size, 1);
  assert.equal(h.sockets[0].readyState, 1);
});

test('status request reconnects after failed bridge and reports current state', async () => {
  const h = harness(true);
  await h.context.testReady;
  await Promise.resolve();
  h.sockets[0].close();
  h.advance(2100);
  const state = await h.send({action: 'status'});
  assert.equal(state.connected, false);
  assert.equal(h.sockets.length, 2, 'checking status should retry a missing bridge');
  h.sockets[1].close();
  await h.send({action: 'status'});
  assert.equal(h.sockets.length, 2, 'repeat status checks respect reconnect cooldown');
});

test('failed connection gets a short bounded retry burst then falls back to alarm', async () => {
  const h = harness(true);
  await h.context.testReady;
  await Promise.resolve();
  h.sockets[0].close();
  assert.equal(h.timers.length, 1);
  assert.equal(h.timers[0].delay, 2000);
  h.advance(2000);
  h.timers.shift().fn();
  assert.equal(h.sockets.length, 2);
  h.sockets[1].close();
  assert.equal(h.timers.length, 1);
  h.advance(2000);
  h.timers.shift().fn();
  assert.equal(h.sockets.length, 3);
  h.sockets[2].close();
  assert.equal(h.timers.length, 0, 'no unbounded error loop');
});

test('unavailable bridge uses alarm retry instead of rapid error loop', async () => {
  const h = harness(true);
  await h.context.testReady;
  await Promise.resolve();
  assert.equal(h.sockets.length, 1);
  h.sockets[0].close(); // Simulate Chrome's connection-refused close.
  assert.equal(h.timers.length, 1, 'one bounded retry is allowed');
  h.advance(30000);
  h.alarm();
  await Promise.resolve();
  assert.equal(h.sockets.length, 2, 'alarm eventually retries');
});

test('saved switch state controls connection on service worker restart', async () => {
  const off = harness(false);
  await off.context.testReady;
  await Promise.resolve();
  assert.equal(off.sockets.length, 1);
  assert.equal((await off.send({action: 'status'})).enabled, false);
  const on = harness(true);
  await on.context.testReady;
  await Promise.resolve();
  assert.equal(on.sockets.length, 1);
  await on.send({action: 'setEnabled', enabled: false});
  on.sockets[0].receive({action: 'open', url: 'https://example.org'});
  await Promise.resolve();
  assert.equal(on.tabs.size, 1, 'stale socket cannot open tabs after switch off');
});


test('DevTools captures bounded network metadata and console output for the owning lease', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const {tab_id} = await run({action: 'open', url: 'https://example.org', owner: 'one'});
  const inspect = (action, owner = 'one') => run({action, tab_id, owner});
  await assert.rejects(run({action: 'devtools_start', tab_id: 3, owner: 'one'}), /access denied/i);
  await assert.rejects(inspect('devtools_start', 'two'), /access denied/i);
  await assert.rejects(inspect('network'), /not recording/i);
  assert.equal(h.debuggerCalls.length, 0);
  await inspect('devtools_start');
  await inspect('devtools_start'); // Idempotent; a second start preserves the buffer.
  assert.deepEqual(h.debuggerCalls, [['attach', tab_id, '1.3'], ['Network.enable', tab_id],
    ['Runtime.enable', tab_id], ['Log.enable', tab_id]]);
  await run({action: 'navigate', tab_id, url: 'https://example.org/page'});
  h.emit(tab_id, 'Network.requestWillBeSent', {requestId: '42', type: 'Fetch', request: {
    method: 'GET', url: 'https://user:password@example.org/api?token=secret#private', headers: {Cookie: 'secret'}, postData: 'secret',
  }});
  h.emit(tab_id, 'Network.responseReceived', {requestId: '42', type: 'Fetch', response: {
    status: 404, url: 'https://example.org/api?token=secret', mimeType: 'text/plain', headers: {'Set-Cookie': 'secret'},
  }});
  h.emit(tab_id, 'Network.loadingFailed', {requestId: '43', type: 'Fetch', errorText: 'net::ERR_FAILED'});
  h.emit(3, 'Log.entryAdded', {entry: {text: 'unowned'}});
  h.emit(tab_id, 'Runtime.consoleAPICalled', {type: 'warning', args: [{value: 'hello'}, {value: 4}, {type: 'object', description: 'Object'}]});
  h.emit(tab_id, 'Runtime.exceptionThrown', {exceptionDetails: {text: 'Uncaught', exception: {description: 'Error: broken'}}});
  h.emit(tab_id, 'Log.entryAdded', {entry: {level: 'error', text: 'browser warning', url: 'https://example.org/page?secret'}});
  await assert.rejects(inspect('console', 'two'), /access denied/i);
  const network = await inspect('network');
  assert.deepEqual(Array.from(network.entries, e => e.kind), ['request', 'response', 'failed']);
  assert.equal(network.entries[0].url, 'https://example.org/api');
  assert.equal(network.entries[1].request_id, '42');
  assert.equal(network.entries[1].status, 404);
  assert.doesNotMatch(JSON.stringify(network), /secret|password|cookie|headers/i);
  const consoleLog = await inspect('console');
  assert.deepEqual(Array.from(consoleLog.entries, e => e.text), ['hello 4 Object', 'Error: broken', 'browser warning']);
  assert.equal(consoleLog.entries[2].url, 'https://example.org/page');
  for (let i = 0; i < 55; i++) h.emit(tab_id, 'Log.entryAdded', {entry: {text: i + ':' + 'a'.repeat(2000)}});
  const bounded = await inspect('console');
  assert.equal(bounded.entries.length, 50);
  assert.equal(bounded.dropped, 8);
  assert.match(bounded.entries[0].text, /^5:/);
  assert.ok(bounded.entries[0].text.length <= 1000);
  await inspect('devtools_stop');
  await assert.rejects(inspect('network'), /not recording/i);
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', tab_id]);
});

test('DevTools releases debugger sessions on disable, tab close, and bridge disconnect', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const start = async (owner = 'one') => {
    const {tab_id} = await run({action: 'open', url: 'https://example.org', owner});
    await run({action: 'devtools_start', tab_id, owner});
    return tab_id;
  };
  const first = await start();
  await h.send({action: 'setEnabled', enabled: false});
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', first]);
  await h.send({action: 'setEnabled', enabled: true});
  await assert.rejects(run({action: 'console', tab_id: first, owner: 'one'}), /not recording/i);
  const second = await start();
  await run({action: 'close', tab_id: second});
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', second]);
  const third = await start('two');
  await run({action: 'close_owner', owner: 'two'});
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', third]);
  const fourth = await start();
  h.externalDetach(fourth);
  await assert.rejects(run({action: 'console', tab_id: fourth, owner: 'one'}), /not recording/i);
  await run({action: 'devtools_start', tab_id: fourth, owner: 'one'});
  h.sockets[0].close();
  await new Promise(setImmediate);
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', fourth]);
  const fifth = await start();
  await h.removeTab(fifth);
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', fifth]);
  const sixth = await start();
  await h.updateTab(sixth, 'about:blank');
  await new Promise(setImmediate);
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', sixth]);
  await assert.rejects(run({action: 'devtools_start', tab_id: sixth, owner: 'one'}), /only http/i);
});

test('DevTools detaches after partial setup fails and allows a fresh start', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const {tab_id} = await run({action: 'open', url: 'https://example.org', owner: 'one'});
  const request = {action: 'devtools_start', tab_id, owner: 'one'};
  h.failCommand('Runtime.enable');
  await assert.rejects(run(request), /debugger command failed/i);
  assert.deepEqual(h.debuggerCalls.at(-1), ['detach', tab_id]);
  await assert.rejects(run({...request, action: 'network'}), /not recording/i);
  h.failCommand(null);
  await run(request);
  assert.equal((await run({...request, action: 'network'})).entries.length, 0);
});


test('network request details separate redirect hops and expose bounded, opt-in content', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const {tab_id} = await run({action: 'open', url: 'https://example.org', owner: 'one'});
  const inspect = (options = {}) => run({action: 'network', tab_id, owner: 'one', ...options});
  await run({action: 'devtools_start', tab_id, owner: 'one'});
  const emit = (event, detail) => h.emit(tab_id, 'Network.' + event, {requestId: 'req', ...detail});
  const first = {url: 'https://example.org/start', method: 'GET', headers: {Authorization: 'hidden-token'}};
  const second = {url: 'https://example.org/next?a=private&a=private', method: 'POST', headers: {'content-type': 'application/json'}, hasPostData: true};
  emit('requestWillBeSentExtraInfo', {headers: {Cookie: 'cookie-token'}});
  emit('requestWillBeSent', {request: first, timestamp: 1, initiator: {type: 'parser', url: first.url}});
  emit('requestWillBeSent', {request: second, timestamp: 2, redirectResponse: {url: first.url, status: 302}});
  emit('responseReceived', {timestamp: 2.1, response: {url: second.url, status: 200, protocol: 'h2', timing: {receiveHeadersEnd: 100}, headers: {'Set-Cookie': 'cookie-token'}}});
  emit('dataReceived', {dataLength: 17000, encodedDataLength: 123});
  emit('loadingFinished', {timestamp: 2.5, encodedDataLength: 234});
  assert.equal((await inspect()).request_count, 1);
  assert.ok(!(await inspect()).entries.some(e => e.headers));
  const detail = await inspect({request_id: 'req'});
  assert.equal(detail.hops[0].response.status, 302);
  assert.equal(detail.hops[0].request.headers.authorization, '[redacted]');
  assert.equal(detail.hops[1].request.url, 'https://example.org/next');
  assert.deepEqual(Array.from(detail.hops[1].request.query_keys), ['a', 'a']);
  assert.equal(detail.hops[1].response.headers['set-cookie'], '[redacted]');
  assert.equal(detail.hops[1].response.protocol, 'h2');
  assert.equal(detail.hops[1].response.timing.receiveHeadersEnd, 100);
  assert.equal(detail.hops[1].duration_ms, 500);
  assert.equal(detail.hops[1].decoded_bytes, 17000);
  assert.equal(detail.hops[1].encoded_bytes, 234);
  assert.equal(detail.extra_headers[0].headers.cookie, '[redacted]');
  assert.doesNotMatch(JSON.stringify(detail), /hidden-token|cookie-token|private/);
  assert.ok(!h.debuggerCalls.some(([method]) => method === 'Network.getResponseBody'));
  const {body} = await inspect({request_id: 'req', network_body: 'response'});
  assert.equal(body.text.length, 16000);
  assert.equal(body.truncated, true);
  await assert.rejects(inspect({request_id: 'missing'}), /not found/i);
  for (let i = 0; i < 100; i++) h.emit(tab_id, 'Network.requestWillBeSent', {requestId: `extra-${i}`, request: first});
  await assert.rejects(inspect({request_id: 'req'}), /not found/i);
});


test('network stream metadata and failure diagnostics do not include message payloads', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const {tab_id} = await run({action: 'open', url: 'https://example.org', owner: 'one'});
  await run({action: 'devtools_start', tab_id, owner: 'one'});
  const read = request_id => run({action: 'network', tab_id, owner: 'one', request_id});
  const emit = (event, requestId, params) => h.emit(tab_id, 'Network.' + event, {requestId, ...params});
  emit('webSocketCreated', 'ws', {url: 'wss://example.org/stream?token=secret'});
  emit('webSocketFrameSent', 'ws', {timestamp: 1, response: {opcode: 1, payloadData: 'secret'}});
  emit('webSocketClosed', 'ws', {timestamp: 2});
  const ws = await read('ws');
  assert.equal(ws.websocket.url, 'wss://example.org/stream');
  assert.equal(ws.stream[0].payload_length, 6);
  assert.equal(ws.websocket.closed_at, 2);
  assert.doesNotMatch(JSON.stringify(ws), /secret/);
  emit('requestWillBeSent', 'sse', {request: {url: 'https://example.org/events', method: 'GET'}, timestamp: 1});
  emit('eventSourceMessageReceived', 'sse', {timestamp: 2, eventName: 'update', data: 'secret'});
  emit('loadingFailed', 'sse', {timestamp: 3, errorText: 'net::ERR_FAILED', blockedReason: 'other', corsErrorStatus: {corsError: 'MissingAllowOriginHeader'}});
  const sse = await read('sse');
  assert.equal(sse.stream[0].event, 'update');
  assert.equal(sse.hops[0].failure.cors_error, 'MissingAllowOriginHeader');
  assert.equal(sse.hops[0].duration_ms, 2000);
  assert.doesNotMatch(JSON.stringify(sse), /secret/);
});


test('request body lookup returns only selected form metadata and preserves wire encoding', async () => {
  const h = harness(true);
  await h.context.testReady;
  const run = h.context.testHandle;
  const {tab_id} = await run({action: 'open', url: 'https://example.org', owner: 'one'});
  const owner = 'one';
  await run({action: 'devtools_start', tab_id, owner});
  const emit = (event, params) => h.emit(tab_id, 'Network.' + event, {requestId: 'search', ...params});
  const formType = 'application/x-www-form-urlencoded; charset=UTF-8';
  emit('requestWillBeSent', {request: {method: 'POST', url: 'https://example.org/-/AjaxSearch/idx_search', hasPostData: true,
    headers: {'Content-Type': formType, Authorization: 'secret-header', Cookie: 'secret-cookie'}}});
  emit('responseReceivedExtraInfo', {statusCode: 200, headers: {'content-type': 'application/json; charset=utf-8'}});
  emit('responseReceived', {response: {status: 200, mimeType: 'application/json'}});
  const read = (request_id = 'search') => run({action: 'network', tab_id, owner, request_id, network_body: 'request'});
  const exact = 'name=A%2fb&name=Yreka+CA&q=%20%2B&empty=&flag&&';
  h.setPostData(exact);
  const result = await read();
  assert.equal(result.request.method, 'POST');
  assert.equal(result.request.url, 'https://example.org/-/AjaxSearch/idx_search');
  assert.equal(result.request.content_type, formType);
  assert.equal(result.response.status, 200);
  assert.equal(result.response.content_type, 'application/json; charset=utf-8');
  assert.equal(result.body.text, exact);
  assert.equal(result.body.status, 'complete');
  assert.equal(result.body.exact, true);
  assert.equal(result.entries, undefined);
  assert.doesNotMatch(JSON.stringify(result), /secret/);
  h.setPostData('v=%2b&%5fcsrf=secret&user%5Bsession_id%5D=secret&v=+&__RequestVerificationToken=secret');
  const redacted = (await read()).body;
  assert.equal(redacted.text, 'v=%2b&%5fcsrf=%5BREDACTED%5D&user%5Bsession_id%5D=%5BREDACTED%5D&v=+&__RequestVerificationToken=%5BREDACTED%5D');
  assert.equal(redacted.status, 'redacted');
  assert.equal(redacted.exact, false);
  h.setPostData('a=' + 'x'.repeat(17000));
  const truncated = (await read()).body;
  assert.equal(truncated.status, 'truncated');
  assert.equal(truncated.text.length, 16000);
  assert.equal(truncated.exact, false);
  h.setPostData('a=' + 'x'.repeat(16000) + '&%csrf=secret');
  const withheld = (await read()).body;
  assert.equal(withheld.status, 'redacted');
  assert.equal(withheld.text, null);
  h.setPostData('name=é');
  assert.match((await read()).body.reason, /original bytes/);
  h.failCommand('Network.getRequestPostData');
  const unavailable = await read();
  assert.equal(unavailable.response.status, 200);
  assert.equal(unavailable.body.status, 'unavailable');
  assert.equal(unavailable.body.text, null);
  assert.match(unavailable.body.reason, /Chrome/);
  assert.ok(!h.debuggerCalls.some(([method]) => method === 'Network.getResponseBody'));
  await assert.rejects(read('missing'), /not found/i);
  h.emit(tab_id, 'Network.requestWillBeSent', {requestId: 'json', request: {method: 'POST', url: 'https://example.org/json', hasPostData: true, headers: {'content-type': 'application/json'}}});
  assert.match((await read('json')).body.reason, /withheld/i);
  h.emit(tab_id, 'Network.requestWillBeSent', {requestId: 'get', request: {method: 'GET', url: 'https://example.org/'}});
  assert.equal((await read('get')).body.status, 'unavailable');
});
