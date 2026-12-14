// Only tab IDs created by this extension can be used for browser actions.
const owned = new Set();
const owners = new Map();
const recordings = new Map();
const inspectionActions = ['devtools_start', 'network', 'console', 'devtools_stop'];
const isWebUrl = url => /^https?:\/\//.test(url || '');
let socket;
let lastAttempt = -Infinity;
let retryTimer;
let retriesLeft = 2;
let enabled = false;
const ready = Promise.all([
  chrome.storage.local.get('enabled'),
  chrome.storage.session.get(['ownedTabs', 'tabOwners']),
]).then(async ([preferences, {ownedTabs = [], tabOwners = {}}]) => {
  enabled = preferences.enabled === true;

  for (const id of ownedTabs) {
    try {
      await chrome.tabs.get(id);
      owned.add(id);
      if (tabOwners[id]) owners.set(id, tabOwners[id]);
    } catch { /* closed while worker slept */ }
  }
  await persistOwned();
});
function persistOwned() {
  return chrome.storage.session.set({ownedTabs: [...owned], tabOwners: Object.fromEntries(owners)});
}

chrome.alarms.create('bridge-check', {periodInMinutes: 0.5});
chrome.alarms.onAlarm.addListener(alarm => {
  if (alarm.name === 'bridge-check') ready.then(() => {
    retriesLeft = 2;
    connect();
  });
});
chrome.tabs.onRemoved.addListener(async id => {
  await ready;
  owned.delete(id);
  owners.delete(id);
  await stopRecording(id);
  await persistOwned();
});
chrome.tabs.onUpdated.addListener((id, change) => {
  if (change.url && !isWebUrl(change.url)) void stopRecording(id);
});
chrome.debugger.onDetach.addListener(({tabId}) => recordings.delete(tabId));
chrome.debugger.onEvent.addListener(recordEvent);
chrome.runtime.onMessage.addListener((message, _sender, respond) => {
  if (message.action === 'status') {
    ready.then(() => {
      connect();
      respond({enabled, connected: enabled && socket?.readyState === WebSocket.OPEN && socket.authenticated === true});
    });
    return true;
  }
  if (message.action === 'setEnabled' && typeof message.enabled === 'boolean') {
    ready.then(async () => {
      // Flip the in-memory gate before persisting so in-flight requests see off immediately.
      enabled = message.enabled;
      const cleanup = enabled ? [] : [...recordings.keys()].map(stopRecording);
      await chrome.storage.local.set({enabled});
      await Promise.all(cleanup);
      connect();
      sendStatus();
      respond({enabled});
    });
    return true;
  }
});

function sendStatus() {
  if (socket?.readyState === WebSocket.OPEN && socket.authenticated) {
    socket.send(JSON.stringify({event: 'status', enabled}));
  }
}

function connect() {
  if (socket && socket.readyState < WebSocket.CLOSING) return;
  if (Date.now() - lastAttempt < 2000) return;
  lastAttempt = Date.now();
  const ws = new WebSocket('ws://127.0.0.1:17777');
  socket = ws;
  ws.authenticated = false;
  ws.addEventListener('message', async event => {
    if (socket !== ws) return;
    const request = JSON.parse(event.data);
    if (request.connected) {
      ws.authenticated = true;
      retriesLeft = 2;
      sendStatus();
      return;
    }
    let reply;
    try { await ready; reply = {result: await handle(request, ws)}; }
    catch (error) { reply = {error: String(error)}; }
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(reply));
  });
  ws.addEventListener('close', () => {
    if (socket !== ws) return;
    socket = undefined;
    for (const id of recordings.keys()) void stopRecording(id);
    if (retryTimer) clearTimeout(retryTimer);
    if (retriesLeft > 0) {
      retriesLeft--;
      retryTimer = setTimeout(() => { retryTimer = undefined; connect(); }, 2000);
    }
    // After the brief burst, the alarm retries on a relaxed cadence.
  });
  ws.addEventListener('error', () => ws.close());
}

async function groupAgentTab(tab) {
  // Reuse a group only through an owned tab in this window, never by scanning
  // pre-existing tabs or adopting somebody else's group by its title.
  let groupId;
  for (const id of owned) {
    if (id === tab.id) continue;
    try {
      const other = await chrome.tabs.get(id);
      if (other.windowId !== tab.windowId || other.groupId === chrome.tabGroups.TAB_GROUP_ID_NONE) continue;
      const group = await chrome.tabGroups.get(other.groupId);
      if (group.title === 'Agent' && group.color === 'green') {
        groupId = group.id;
        break;
      }
    } catch { /* The other owned tab or its group was closed. */ }
  }
  const id = await chrome.tabs.group(groupId === undefined ? {tabIds: [tab.id]} : {tabIds: [tab.id], groupId});
  await chrome.tabGroups.update(id, {title: 'Agent', color: 'green'});
}

function safeUrl(url) {
  const parsed = new URL(url);
  if (!['http:', 'https:'].includes(parsed.protocol)) throw Error('Only HTTP(S) URLs are allowed');
  return parsed.href;
}

function clip(value) {
  return typeof value === 'string' ? value.slice(0, 1000) : undefined;
}

function diagnosticUrl(value) {
  if (!isWebUrl(value)) return undefined;
  try {
    const url = new URL(value);
    return clip(url.origin + url.pathname);
  } catch { return undefined; }
}

function append(buffer, entry) {
  if (buffer.entries.length === 50) {
    buffer.entries.shift();
    buffer.dropped++;
  }
  buffer.entries.push(entry);
}

const MAX_REQUESTS = 100;
const MAX_HOPS = 10;
const BODY_LIMIT = 16000;
const safeHeaderValues = new Set([
  'accept', 'accept-encoding', 'accept-language', 'age', 'allow', 'cache-control',
  'content-encoding', 'content-length', 'content-type', 'date', 'expires', 'last-modified',
  'pragma', 'server', 'transfer-encoding', 'vary',
]);

function diagnosticHeaders(headers = {}) {
  const selected = Object.entries(headers).slice(0, 48);
  return Object.fromEntries(selected.map(([name, value]) => {
    const key = name.toLowerCase();
    return [key.slice(0, 120), safeHeaderValues.has(key) ? value.slice(0, 160) : '[redacted]'];
  }));
}

function queryKeys(raw) {
  try {
    const keys = [];
    for (const key of new URL(raw).searchParams.keys()) {
      if (keys.length === 32) break;
      keys.push(clip(key));
    }
    return keys;
  } catch { return []; }
}

function responseDetail(response = {}) {
  return {
    url: diagnosticUrl(response.url), status: response.status, status_text: clip(response.statusText),
    headers: diagnosticHeaders(response.headers), mime_type: clip(response.mimeType),
    protocol: clip(response.protocol), remote_ip: clip(response.remoteIPAddress), remote_port: response.remotePort,
    connection_id: response.connectionId, connection_reused: response.connectionReused,
    from_disk_cache: response.fromDiskCache, from_prefetch_cache: response.fromPrefetchCache,
    from_service_worker: response.fromServiceWorker, service_worker_source: clip(response.serviceWorkerResponseSource),
    timing: response.timing, security_state: clip(response.securityState),
    tls: response.securityDetails && {
      protocol: clip(response.securityDetails.protocol), cipher: clip(response.securityDetails.cipher),
      issuer: clip(response.securityDetails.issuer), subject: clip(response.securityDetails.subjectName),
      valid_from: response.securityDetails.validFrom, valid_to: response.securityDetails.validTo,
    },
  };
}

function recordRequest(recording, method, p) {
  if (typeof p.requestId !== 'string' || p.requestId.length > 1000) return;
  const {requests} = recording;
  let detail = requests.get(p.requestId);
  if (!detail) {
    if (!['Network.requestWillBeSent', 'Network.requestWillBeSentExtraInfo',
      'Network.responseReceivedExtraInfo', 'Network.webSocketCreated'].includes(method)) return;
    if (method === 'Network.requestWillBeSent' && !isWebUrl(p.request.url)) return;
    if (requests.size === MAX_REQUESTS) {
      requests.delete(requests.keys().next().value);
      recording.requestsDropped++;
    }
    detail = {request_id: p.requestId, hops: [], extra_headers: [], stream: [], stream_dropped: 0, hops_dropped: 0};
    requests.set(p.requestId, detail);
  }
  const hop = detail.hops.at(-1);
  const stream = entry => {
    if (detail.stream.length === 10) { detail.stream.shift(); detail.stream_dropped++; }
    detail.stream.push(entry);
  };
  switch (method) {
    case 'Network.requestWillBeSent': {
      const url = diagnosticUrl(p.request.url);
      if (!url) return;
      if (hop && p.redirectResponse) {
        hop.response = responseDetail(p.redirectResponse);
        hop.encoded_bytes = p.redirectResponse.encodedDataLength;
        hop.redirect = true;
        finishHop(hop, p.timestamp);
      }
      if (detail.hops.length === MAX_HOPS) { detail.hops.shift(); detail.hops_dropped++; }
      detail.hops.push({
        request: {url, query_keys: queryKeys(p.request.url), method: clip(p.request.method),
          headers: diagnosticHeaders(p.request.headers), has_post_data: p.request.hasPostData === true,
          initial_priority: clip(p.request.initialPriority), referrer_policy: clip(p.request.referrerPolicy)},
        type: clip(p.type), frame_id: clip(p.frameId), loader_id: clip(p.loaderId),
        document_url: diagnosticUrl(p.documentURL), wall_time: p.wallTime, started_at: p.timestamp,
        initiator: p.initiator && {type: clip(p.initiator.type), url: diagnosticUrl(p.initiator.url),
          line: p.initiator.lineNumber, column: p.initiator.columnNumber,
          stack: p.initiator.stack?.callFrames?.slice(0, 8).map(f => ({
            function: clip(f.functionName), url: diagnosticUrl(f.url), line: f.lineNumber, column: f.columnNumber,
          }))},
      });
      break;
    }
    case 'Network.requestWillBeSentExtraInfo':
    case 'Network.responseReceivedExtraInfo':
      // ExtraInfo can arrive before its paired event, and some hops lack it.
      // Keep its arrival order rather than guessing which redirect hop owns it.
      if (detail.extra_headers.length < 20) detail.extra_headers.push({
        kind: method === 'Network.requestWillBeSentExtraInfo' ? 'request' : 'response',
        headers: diagnosticHeaders(p.headers), status: p.statusCode,
        blocked_cookie_reasons: (p.blockedCookies ?? p.associatedCookies ?? []).slice(0, 10)
          .map(cookie => cookie.blockedReasons?.slice(0, 8)).filter(reasons => reasons?.length),
      });
      break;
    case 'Network.responseReceived':
      if (hop) { hop.response = responseDetail(p.response); hop.response_at = p.timestamp; hop.type = clip(p.type) ?? hop.type; }
      break;
    case 'Network.dataReceived':
      if (hop) {
        hop.decoded_bytes = (hop.decoded_bytes ?? 0) + p.dataLength;
        hop.encoded_data_bytes = (hop.encoded_data_bytes ?? 0) + p.encodedDataLength;
      }
      break;
    case 'Network.loadingFinished':
      if (hop) { finishHop(hop, p.timestamp); hop.encoded_bytes = p.encodedDataLength; detail.finished = true; }
      break;
    case 'Network.loadingFailed':
      if (hop) {
        finishHop(hop, p.timestamp);
        hop.failure = {error: clip(p.errorText), canceled: p.canceled, blocked_reason: clip(p.blockedReason),
          cors_error: clip(p.corsErrorStatus?.corsError)};
      }
      break;
    case 'Network.requestServedFromCache':
      if (hop) hop.served_from_cache = true;
      break;
    case 'Network.resourceChangedPriority':
      if (hop) hop.final_priority = clip(p.newPriority);
      break;
    case 'Network.webSocketCreated': {
      // URL's origin is preserved, but credentials and query values are not.
      try {
        const url = new URL(p.url);
        if (['ws:', 'wss:'].includes(url.protocol)) detail.websocket = {url: clip(url.origin + url.pathname), query_keys: queryKeys(p.url)};
      } catch { /* Invalid URL. */ }
      break;
    }
    case 'Network.webSocketWillSendHandshakeRequest':
      if (detail.websocket) detail.websocket.request_headers = diagnosticHeaders(p.request.headers);
      break;
    case 'Network.webSocketHandshakeResponseReceived':
      if (detail.websocket) detail.websocket.response = responseDetail(p.response);
      break;
    case 'Network.webSocketFrameReceived':
    case 'Network.webSocketFrameSent':
      if (detail.websocket) stream({kind: method.endsWith('Sent') ? 'sent' : 'received',
        timestamp: p.timestamp, opcode: p.response.opcode, payload_length: p.response.payloadData?.length});
      break;
    case 'Network.webSocketClosed':
      if (detail.websocket) detail.websocket.closed_at = p.timestamp;
      break;
    case 'Network.eventSourceMessageReceived':
      if (hop) stream({kind: 'event_source', timestamp: p.timestamp, event: clip(p.eventName), payload_length: p.data?.length});
      break;
  }
}

function finishHop(hop, timestamp) {
  hop.finished_at = timestamp;
  if (Number.isFinite(timestamp) && Number.isFinite(hop.started_at)) {
    hop.duration_ms = Math.round((timestamp - hop.started_at) * 1000000) / 1000;
  }
}

function sanitizeFormBody(payload) {
  // Decode only names for classification. Never parse and reserialize the form:
  // that would change repeated fields, percent-escape case, and encoded spaces.
  let redacted = false;
  const sanitized = [];
  for (const field of payload.split('&')) {
    const equals = field.indexOf('=');
    const name = equals < 0 ? field : field.slice(0, equals);
    let key;
    try { key = decodeURIComponent(name.replace(/\+/g, ' ')).toLowerCase().replace(/[^a-z0-9]/g, ''); }
    catch { return {status: 'redacted', text: null, exact: false, redacted: true, reason: 'A malformed form field name prevented safe redaction'}; }
    if (/csrf|xsrf|forgery|session|sessid|phpsess|jsess|aspsess|sid$|token|authorization|authentication|cookie|password|passwd|apikey|secret|nonce|credential/.test(key)) {
      // A bare field can itself be a credential. Don't retain its name in that case.
      sanitized.push(equals < 0 ? '%5BREDACTED%5D' : `${name}=%5BREDACTED%5D`);
      redacted = true;
    } else {
      sanitized.push(field);
    }
  }
  const text = sanitized.join('&');
  const truncated = text.length > BODY_LIMIT;
  return {status: redacted ? 'redacted' : truncated ? 'truncated' : 'complete',
    text: text.slice(0, BODY_LIMIT), exact: !redacted && !truncated,
    redacted, truncated};
}

async function requestBodyResult(id, recording, detail, hop) {
  const result = {tab_id: id, request_id: detail.request_id,
    request: {method: hop?.request.method ?? null, url: hop?.request.url ?? null,
      content_type: hop?.request.headers['content-type'] ?? null},
    response: {status: hop?.response?.status ?? null,
      content_type: hop?.response?.headers['content-type'] ?? null, mime_type: hop?.response?.mime_type ?? null}};
  // ExtraInfo is not hop-correlated for redirects. Only use it when there was one hop.
  if (detail.hops.length === 1 && !detail.hops_dropped) {
    for (const {kind, headers} of detail.extra_headers) {
      result[kind].content_type ??= headers['content-type'] ?? null;
    }
  }
  const withBody = body => ({...result, body: {kind: 'request', ...body}});
  const unavailable = reason => withBody({status: 'unavailable', text: null, exact: false, reason});
  if (!hop?.request.has_post_data) return unavailable('Chrome did not report a request body for the final hop');
  if (result.request.content_type?.split(';', 1)[0].trim().toLowerCase() !== 'application/x-www-form-urlencoded') {
    return withBody({status: 'redacted', text: null, exact: false, redacted: true,
      reason: 'Body withheld: credential redaction is only supported for URL-encoded forms'});
  }
  let response;
  try {
    response = await chrome.debugger.sendCommand({tabId: id}, 'Network.getRequestPostData', {requestId: detail.request_id});
  } catch { /* Chrome may not have retained the POST data. */ }
  if (!enabled || recording.stopping || recordings.get(id) !== recording) throw Error('DevTools recording was interrupted');
  if (detail.hops.at(-1) !== hop) return unavailable('Request redirected during lookup; retry for the final hop');
  if (typeof response?.postData !== 'string') return unavailable('Chrome did not return the POST body');
  if (!/^[\x20-\x7e]*$/.test(response.postData)) {
    return unavailable('Chrome returned non-ASCII form data as text; the original bytes cannot be verified');
  }
  return withBody(sanitizeFormBody(response.postData));
}

async function networkResult(id, recording, {request_id: requestId, network_body: bodyKind}) {
  if (bodyKind != null && (!requestId || !['request', 'response'].includes(bodyKind))) throw Error('Invalid network body selection');
  if (requestId == null) return {
    tab_id: id, ...recording.network, request_count: recording.requests.size, requests_dropped: recording.requestsDropped,
    requests: [...recording.requests.values()].slice(-50).map(detail => {
      const hop = detail.hops.at(-1);
      return {request_id: detail.request_id, url: hop?.request.url ?? detail.websocket?.url,
        method: hop?.request.method, status: hop?.response?.status, type: hop?.type ?? (detail.websocket ? 'WebSocket' : undefined),
        duration_ms: hop?.duration_ms, encoded_bytes: hop?.encoded_bytes, error: hop?.failure?.error};
    }),
  };
  const detail = recording.requests.get(requestId);
  if (!detail) throw Error('Network request ID not found in this recording');
  if (!bodyKind) return {tab_id: id, ...detail};
  const hop = detail.hops.at(-1);
  if (bodyKind === 'request') return requestBodyResult(id, recording, detail, hop);
  if (!detail.finished) throw Error('Response body requires a completed request');
  const result = await chrome.debugger.sendCommand({tabId: id}, 'Network.getResponseBody', {requestId});
  if (!enabled || recording.stopping || recordings.get(id) !== recording) throw Error('DevTools recording was interrupted');
  const payload = result.body;
  if (typeof payload !== 'string') throw Error('Chrome did not retain this body');
  return {tab_id: id, request_id: requestId, body: {kind: bodyKind, text: payload.slice(0, BODY_LIMIT),
    base64_encoded: result.base64Encoded === true, truncated: payload.length > BODY_LIMIT}};
}

function recordEvent({tabId}, method, params) {
  const recording = recordings.get(tabId);
  if (!enabled || !owned.has(tabId) || !recording || recording.stopping) return;
  if (method.startsWith('Network.')) recordRequest(recording, method, params);
  switch (method) {
    case 'Network.requestWillBeSent': {
      const url = diagnosticUrl(params.request.url);
      if (!url) return;
      const common = {request_id: clip(params.requestId), type: clip(params.type)};
      if (params.redirectResponse) {
        const previous = params.redirectResponse;
        append(recording.network, {kind: 'response', ...common, url: diagnosticUrl(previous.url), status: previous.status, redirect: true});
      }
      append(recording.network, {kind: 'request', ...common, method: clip(params.request.method), url});
      break;
    }
    case 'Network.responseReceived': {
      const {response} = params;
      const url = diagnosticUrl(response.url);
      if (url) append(recording.network, {
        kind: 'response', request_id: clip(params.requestId), type: clip(params.type),
        url, status: response.status, mime_type: clip(response.mimeType),
      });
      break;
    }
    case 'Network.loadingFailed':
      append(recording.network, {
        kind: 'failed', request_id: clip(params.requestId), type: clip(params.type), error: clip(params.errorText),
      });
      break;
    case 'Runtime.consoleAPICalled':
      append(recording.console, {
        kind: 'console', level: clip(params.type),
        text: clip(params.args.slice(0, 20).map(arg => clip(
          arg.value === null || ['number', 'string', 'boolean'].includes(typeof arg.value)
            ? String(arg.value) : arg.unserializableValue ?? arg.description ?? arg.type,
        )).join(' ')),
      });
      break;
    case 'Runtime.exceptionThrown': {
      const details = params.exceptionDetails;
      append(recording.console, {
        kind: 'exception', level: 'error', text: clip(details.exception?.description ?? details.text),
        url: diagnosticUrl(details.url), line: details.lineNumber,
      });
      break;
    }
    case 'Log.entryAdded': {
      const {entry} = params;
      append(recording.console, {
        kind: 'log', level: clip(entry.level), text: clip(entry.text), url: diagnosticUrl(entry.url),
      });
      break;
    }
  }
}

async function stopRecording(id) {
  const recording = recordings.get(id);
  if (!recording) return false;
  // Stop accepting events immediately, but keep the slot occupied until detach finishes.
  if (!recording.stopping) recording.stopping = (async () => {
    try {
      await recording.attached;
      await chrome.debugger.detach({tabId: id});
    } catch { /* Attach may have failed, or Chrome may already have detached. */ }
    finally {
      if (recordings.get(id) === recording) recordings.delete(id);
    }
  })();
  await recording.stopping;
  return true;
}

async function inspect(action, id, request) {
  if (action === 'devtools_stop') return {tab_id: id, stopped: await stopRecording(id)};
  let recording = recordings.get(id);
  if (action !== 'devtools_start') {
    if (!recording || recording.stopping) throw Error('DevTools is not recording. Call devtools_start first.');
    return action === 'network' ? networkResult(id, recording, request) : {tab_id: id, ...recording.console};
  }
  if (!recording) {
    const target = {tabId: id};
    recording = {
      attached: chrome.debugger.attach(target, '1.3'),
      requests: new Map(), requestsDropped: 0,
      network: {entries: [], dropped: 0}, console: {entries: [], dropped: 0},
    };
    recordings.set(id, recording);
    const checkRecording = () => {
      if (recording.stopping || recordings.get(id) !== recording) throw Error('DevTools recording was interrupted');
    };
    recording.started = (async () => {
      await recording.attached;
      for (const method of ['Network.enable', 'Runtime.enable', 'Log.enable']) {
        checkRecording();
        await chrome.debugger.sendCommand(target, method, method === 'Network.enable' ? {
          maxTotalBufferSize: 8000000, maxResourceBufferSize: 1000000, maxPostDataSize: 0,
        } : undefined);
      }
      checkRecording();
    })();
  }
  try {
    await recording.started;
    if (recording.stopping || recordings.get(id) !== recording) throw Error('DevTools recording was interrupted');
  } catch (error) {
    if (recordings.get(id) === recording) await stopRecording(id);
    throw error;
  }
  return {tab_id: id, recording: true};
}

async function handle(request, ws) {
  const {action, tab_id: id} = request;
  if (action === 'close_owner') {
    const ids = [...owners].filter(([, owner]) => owner === request.owner).map(([tabId]) => tabId);
    for (const tabId of ids) {
      owned.delete(tabId);
      owners.delete(tabId);
      await stopRecording(tabId);
      try { await chrome.tabs.remove(tabId); } catch { /* user closed tab first */ }
    }
    await persistOwned();
    return {closed: ids.length};
  }
  if (!enabled) throw Error('Agent Live Tabs is disabled');
  if (action === 'open') {
    const url = safeUrl(request.url);
    const focus = request.focus === true;
    const tab = await chrome.tabs.create({url, active: focus});
    owned.add(tab.id);
    if (request.owner) owners.set(tab.id, request.owner);
    await persistOwned();
    await groupAgentTab(tab);
    if (focus) await chrome.windows.update(tab.windowId, {focused: true});
    return {tab_id: tab.id, url};
  }
  if (!owned.has(id)) throw Error('Tab not opened by Agent; access denied');
  const tab = await chrome.tabs.get(id);
  if (action === 'close') {
    owned.delete(id);
    owners.delete(id);
    await stopRecording(id);
    await persistOwned();
    await chrome.tabs.remove(id);
    return {closed: id};
  }
  if (action === 'navigate') {
    const url = safeUrl(request.url);
    await chrome.tabs.update(id, {url});
    return {tab_id: id, url};
  }
  if (inspectionActions.includes(action)) {
    if (!enabled || !owned.has(id) || !owners.has(id) || owners.get(id) !== request.owner ||
        (ws && (socket !== ws || ws.readyState !== WebSocket.OPEN || !ws.authenticated))) {
      throw Error('DevTools access denied; use a tab opened by this agent session');
    }
    if (action !== 'devtools_stop' && !isWebUrl(tab.url)) throw Error('Only HTTP(S) pages can be accessed');
    return inspect(action, id, request);
  }
  if (!isWebUrl(tab.url)) throw Error('Only HTTP(S) pages can be accessed');
  if (action === 'screenshot') {
    // Chrome captures the active tab in a window, not an arbitrary background tab.
    // Never activate or focus a tab just to take a screenshot.
    const [active] = await chrome.tabs.query({active: true, windowId: tab.windowId});
    if (active?.id !== id) throw Error('Screenshot requires the Agent tab to be the active tab in its window; open with focus:true only when the user explicitly requests focus.');
    const image = await chrome.tabs.captureVisibleTab(tab.windowId, {format: 'png'});
    const [stillActive] = await chrome.tabs.query({active: true, windowId: tab.windowId});
    if (stillActive?.id !== id) throw Error('Active tab changed during screenshot; image discarded');
    return {tab_id: id, url: tab.url, image};
  }
  if (!['snapshot', 'click', 'type', 'scroll'].includes(action)) throw Error('Unknown action');
  const [{result}] = await chrome.scripting.executeScript({
    target: {tabId: id},
    func: pageAction,
    args: [action, request.selector, request.text, request.pixels],
  });
  if (result.error) throw Error(result.error);
  if (action === 'snapshot') {
    const current = await chrome.tabs.get(id);
    const group = current.groupId === chrome.tabGroups.TAB_GROUP_ID_NONE
      ? null : await chrome.tabGroups.get(current.groupId);
    return {tab_id: id, url: current.url, group: group && {id: group.id, title: group.title, color: group.color}, ...result};
  }
  return {tab_id: id, url: tab.url, ...result};
}

// Runs in the page's isolated world; never accepts arbitrary JavaScript from the agent.
function pageAction(action, selector, text, pixels) {
  try {
    if (action === 'snapshot') return {title: document.title, text: document.body?.innerText || '', links: [...document.querySelectorAll('a[href]')].map(a => ({text: a.innerText, href: a.href}))};
    if (action === 'scroll') { window.scrollBy(0, pixels ?? 600); return {scrolled: true}; }
    const el = document.querySelector(selector);
    if (!el) throw Error(`No element matching ${selector}`);
    if (action === 'click') { el.click(); return {clicked: true}; }
    if (action === 'type') {
      if (!('value' in el)) throw Error('Element is not a form input');
      el.focus();
      const prototype = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
      if (setter) setter.call(el, text); else el.value = text;
      el.dispatchEvent(new Event('input', {bubbles: true}));
      el.dispatchEvent(new Event('change', {bubbles: true}));
      return {typed: true};
    }
  } catch (error) { return {error: String(error)}; }
}

ready.then(connect);
