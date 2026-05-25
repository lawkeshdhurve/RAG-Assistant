// ── Session Management ────────────────────────────────────────────────────────
function generateSessionId() {
  return 'sess_' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

let sessionId = localStorage.getItem('rag_session_id');
if (!sessionId) {
  sessionId = generateSessionId();
  localStorage.setItem('rag_session_id', sessionId);
}

document.getElementById('session-id-display').textContent = sessionId.slice(0, 16);

// ── Health Check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch('/health');
    const data = await res.json();
    const dot = document.getElementById('status-dot');
    const text = document.getElementById('status-text');
    const detail = document.getElementById('status-detail');
    const chunks = document.getElementById('chunks-count');

    if (data.status === 'healthy') {
      dot.className = 'dot online';
      text.textContent = 'Online';
      detail.style.display = 'flex';
      chunks.textContent = `${data.chunks_loaded} chunks indexed`;
    }
  } catch {
    document.getElementById('status-dot').className = 'dot error';
    document.getElementById('status-text').textContent = 'Backend offline';
  }
}
checkHealth();

// ── DOM Refs ──────────────────────────────────────────────────────────────────
const messagesEl = document.getElementById('messages');
const inputEl = document.getElementById('message-input');
const sendBtn = document.getElementById('btn-send');
const welcomeEl = document.getElementById('welcome');
let isLoading = false;

// ── Input Handling ────────────────────────────────────────────────────────────
inputEl.addEventListener('input', () => {
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + 'px';
  sendBtn.disabled = inputEl.value.trim() === '' || isLoading;
});

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) sendMessage();
  }
});

sendBtn.addEventListener('click', sendMessage);
document.getElementById('btn-clear').addEventListener('click', clearConversation);
document.getElementById('btn-new-chat').addEventListener('click', clearConversation);

// Mobile nav
const sidebar = document.getElementById('sidebar');
const overlay = document.getElementById('sidebar-overlay');
const btnMenu = document.getElementById('btn-menu');
const btnNewMobile = document.getElementById('btn-new-chat-mobile');

if (btnMenu) btnMenu.addEventListener('click', () => {
  sidebar.classList.add('open');
  overlay.classList.add('active');
});
if (overlay) overlay.addEventListener('click', () => {
  sidebar.classList.remove('open');
  overlay.classList.remove('active');
});
if (btnNewMobile) btnNewMobile.addEventListener('click', clearConversation);

// ── Suggestion Chips ──────────────────────────────────────────────────────────
function sendSuggestion(btn) {
  // Use innerText to get only visible text (excludes SVG internals)
  const text = btn.innerText.trim();
  inputEl.value = text;
  inputEl.dispatchEvent(new Event('input'));
  sendMessage();
}

// ── Send Message ──────────────────────────────────────────────────────────────
async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text || isLoading) return;

  hideWelcome();
  appendMessage('user', text);

  inputEl.value = '';
  inputEl.style.height = 'auto';
  sendBtn.disabled = true;
  isLoading = true;

  const typingEl = showTyping();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId, message: text }),
    });

    removeTyping(typingEl);

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
      appendMessage('bot', `⚠️ ${err.detail || err.error || 'Something went wrong.'}`, null, true);
    } else {
      const data = await res.json();
      appendMessage('bot', data.reply, {
        chunks: data.retrievedChunks,
        score: data.bestScore,
        tokens: data.tokensUsed,
      });
    }
  } catch (e) {
    removeTyping(typingEl);
    appendMessage('bot', '⚠️ Could not connect to the server. Is the backend running?', null, true);
  } finally {
    isLoading = false;
    sendBtn.disabled = inputEl.value.trim() === '';
    inputEl.focus();
  }
}

// ── DOM Helpers ───────────────────────────────────────────────────────────────
function hideWelcome() {
  if (welcomeEl) welcomeEl.style.display = 'none';
}

function appendMessage(role, text, meta = null, isError = false) {
  const msg = document.createElement('div');
  msg.className = `message ${role}${isError ? ' error' : ''}`;

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'user' ? '👤' : '🤖';

  const bubbleWrap = document.createElement('div');
  bubbleWrap.className = 'bubble-wrap';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;

  bubbleWrap.appendChild(bubble);

  if (role === 'bot' && meta) {
    const metaEl = document.createElement('div');
    metaEl.className = 'meta';
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    metaEl.innerHTML = `
      <span>${time}</span>
      <span class="meta-chip ${meta.chunks > 0 ? 'highlight' : ''}">${meta.chunks} chunk${meta.chunks !== 1 ? 's' : ''}</span>
      <span class="meta-chip">score ${meta.score.toFixed(2)}</span>
      <span class="meta-chip">${meta.tokens} tokens</span>
    `;
    bubbleWrap.appendChild(metaEl);
  }

  msg.appendChild(avatar);
  msg.appendChild(bubbleWrap);
  messagesEl.appendChild(msg);
  scrollToBottom();
}

function showTyping() {
  const el = document.createElement('div');
  el.className = 'typing-indicator';
  el.innerHTML = `
    <div class="avatar">🤖</div>
    <div class="typing-dots">
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
    </div>
  `;
  messagesEl.appendChild(el);
  scrollToBottom();
  return el;
}

function removeTyping(el) {
  if (el && el.parentNode) el.parentNode.removeChild(el);
}

function scrollToBottom() {
  messagesEl.scrollTo({ top: messagesEl.scrollHeight, behavior: 'smooth' });
}

// ── Clear Conversation ────────────────────────────────────────────────────────
async function clearConversation() {
  // Close mobile sidebar
  sidebar.classList.remove('open');
  overlay.classList.remove('active');

  try {
    await fetch('/api/clear', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId }),
    });
  } catch { /* silently ignore */ }

  sessionId = generateSessionId();
  localStorage.setItem('rag_session_id', sessionId);
  document.getElementById('session-id-display').textContent = sessionId.slice(0, 16);

  // Reset UI
  messagesEl.innerHTML = '';
  messagesEl.appendChild(welcomeEl);
  welcomeEl.style.display = '';
  inputEl.focus();
}
