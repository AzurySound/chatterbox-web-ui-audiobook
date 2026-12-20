const $ = (id) => document.getElementById(id);

const esc = (s) => String(s ?? '')
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;')
  .replace(/'/g, '&#39;');

const fmtDuration = (sec) => {
  if (sec == null || !Number.isFinite(sec)) return null;
  const total = Math.max(0, Math.round(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
};

function autoResizeTextarea(el, opts = {}) {
  if (!el) return;
  const minH = opts.minHeight ?? 88;
  const maxH = opts.maxHeight ?? 340;
  el.style.height = 'auto';
  const next = Math.max(minH, Math.min(maxH, el.scrollHeight + 2));
  el.style.height = `${next}px`;
  el.style.overflowY = el.scrollHeight > maxH ? 'auto' : 'hidden';
}

const state = {
  projects: [],
  activeProject: null,
  voices: [],
  gpu: { name: 'NVIDIA GPU', vram_used_gb: 0, vram_total_gb: 24, worker_loaded: false, worker_model: null, warnings: [] },
  job: { status: 'idle', logs: [], pause_after_chapter: false },
  tagJob: { status: 'idle' },
  filter: 'all',
  projectSearch: '',
  chapterSearch: '',
  sidebarOpen: true,
  logsOpen: false,
  playingTarget: null, // 'prelude' or chapter index
  audioSpeeds: [1.0, 1.25, 1.5, 0.85],
  audioSpeedIdx: 0,
  bookSetupTab: 'dictionary',
  eventSource: null,
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  let data = null;
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    data = await res.json();
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

function showToast(msg, tone = 'success') {
  const el = $('toast');
  $('toastText').textContent = msg;
  $('toastDot').style.background = `var(--${tone})`;
  el.classList.remove('hidden');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add('hidden'), 3000);
}

// --- Theme (matches OS by default, manual override persisted) ---
function applyTheme(pref) {
  const root = document.documentElement;
  if (pref === 'light' || pref === 'dark') {
    root.setAttribute('data-theme', pref);
  } else {
    root.removeAttribute('data-theme');
  }
  const isDark = pref === 'dark' || (!pref && window.matchMedia('(prefers-color-scheme: dark)').matches);
  $('themeSunIcon').classList.toggle('hidden', !isDark);
  $('themeMoonIcon').classList.toggle('hidden', isDark);
}

function initTheme() {
  const saved = localStorage.getItem('chatterbox_theme');
  applyTheme(saved);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (!localStorage.getItem('chatterbox_theme')) applyTheme(null);
  });
  $('themeToggleBtn').onclick = () => {
    const isCurrentlyDark = document.documentElement.getAttribute('data-theme') === 'dark' ||
      (!document.documentElement.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
    const next = isCurrentlyDark ? 'light' : 'dark';
    localStorage.setItem('chatterbox_theme', next);
    applyTheme(next);
  };
}

// --- Data Loading ---
async function refreshProjects() {
  const data = await api('/api/projects');
  state.projects = data.projects || [];
  renderSidebar();
}

async function selectProject(projectId) {
  if (!projectId) {
    state.activeProject = null;
    renderAll();
    return;
  }
  const detail = await api(`/api/projects/${encodeURIComponent(projectId)}`);
  state.activeProject = detail;
  localStorage.setItem('chatterbox_active_project', projectId);
  renderAll();
}

async function refreshVoices() {
  const data = await api('/api/voices');
  state.voices = data.voices || [];
  const sel = $('engineVoiceSelect');
  if (typeof buildGroupedVoiceOptions === 'function') {
    const meta = {};
    const names = [];
    for (const v of state.voices) {
      names.push(v.name);
      if (v.meta) meta[v.name] = v.meta;
    }
    const cur = state.activeProject?.voice || 'Default Voice';
    sel.innerHTML = `<option value="Default Voice" ${cur === 'Default Voice' ? 'selected' : ''}>Default Voice</option>`
      + buildGroupedVoiceOptions(names, cur, '— Other —', meta, null).replace(/^<option value="">[^<]*<\/option>/, '');
  } else {
    sel.innerHTML = state.voices.map(v => `<option value="${esc(v.name)}">${esc(v.name)}</option>`).join('');
  }
  if (state.activeProject) sel.value = state.activeProject.voice;
}

async function refreshGpuStatus() {
  try {
    state.gpu = await api('/api/gpu/status');
    renderGpu();
  } catch (_) {}
}

// --- Rendering ---
function renderSidebar() {
  const q = state.projectSearch.trim().toLowerCase();
  const list = $('projectList');
  list.innerHTML = '';

  const filtered = state.projects.filter(p =>
    !q || p.title.toLowerCase().includes(q) || p.author.toLowerCase().includes(q) || p.id.toLowerCase().includes(q)
  );

  if (!filtered.length) {
    list.innerHTML = `<div style="padding:18px 10px;text-align:center;font-size:12px;color:var(--muted-foreground);">No projects found</div>`;
    return;
  }

  filtered.forEach(p => {
    const isActive = state.activeProject?.id === p.id;
    const btn = document.createElement('button');
    btn.className = `project-item ${isActive ? 'active' : ''}`;
    btn.innerHTML = `
      <div class="project-item-top">
        <div style="min-width:0;flex:1;">
          <div class="project-item-title">${esc(p.title)}</div>
          <div class="project-item-author">${esc(p.author)}</div>
        </div>
        ${p.has_m4b ? `<span class="pill pill-success font-mono" style="font-size:10.5px;">M4B</span>` : ''}
      </div>
      <div class="project-item-prog">
        <div class="track track-sm" style="flex:1;">
          <div class="fill ${p.progress_pct === 100 ? 'fill-success' : 'fill-primary'}" style="width:${p.progress_pct}%"></div>
        </div>
        <span class="font-mono tabular-nums" style="font-size:11px;color:var(--muted-foreground);">${p.done_chapters}/${p.total_chapters}</span>
      </div>
    `;
    btn.onclick = () => {
      closeDrawer();
      selectProject(p.id).catch(e => showToast(e.message, 'error'));
    };
    list.appendChild(btn);
  });
}

function isVerifiedFullCast(c) {
  const tb = String(c?.tagged_by || '');
  return tb.startsWith('llm:') || tb === 'external_llm' || tb === 'manual';
}

function renderHeader() {
  const p = state.activeProject;
  if (!p) {
    $('headerBookTitle').textContent = 'No Project Selected';
    $('headerBookProgressPill').classList.add('hidden');
    $('headerBookMeta').textContent = 'Select a book from the library or upload an EPUB';
    $('compileM4bLabel').textContent = 'Compile M4B';
    return;
  }
  $('headerBookTitle').textContent = p.title;
  $('headerBookProgressPill').classList.remove('hidden');
  $('headerBookProgressPill').textContent = `${p.progress_pct}% · ${p.done_chapters}/${p.total_chapters} ch`;
  const verifiedCount = (p.chapters || []).filter(isVerifiedFullCast).length;
  const fcMeta = verifiedCount > 0
    ? ` · ${p.full_cast_enabled !== false ? '🎭' : 'Solo'} ${verifiedCount}/${p.total_chapters} tagged`
    : '';
  $('headerBookMeta').textContent = `${p.author} · ${p.voice.replace(/\.(mp3|wav)$/i, '')}${fcMeta}`;
  $('compileM4bLabel').textContent = p.has_m4b ? 'Download M4B' : 'Compile M4B';
}

function renderGpu() {
  const g = state.gpu;
  const loaded = !!g.worker_loaded;
  $('gpuDot').style.background = loaded ? 'var(--success)' : 'var(--muted-foreground)';
  $('gpuLabel').textContent = g.vram_used_gb > 0 ? `VRAM ${g.vram_used_gb.toFixed(1)}G` : (loaded ? 'GPU Ready' : 'GPU Idle');
  $('gpuStateChip').textContent = g.is_generating ? 'Generating' : (loaded ? 'Loaded' : 'Unloaded');
  $('gpuStateChip').className = `pill ${loaded ? 'pill-success' : 'pill-muted'}`;
  $('gpuNameText').textContent = g.name || 'NVIDIA GPU';
  $('gpuVramText').textContent = `${(g.vram_used_gb || 0).toFixed(1)} / ${(g.vram_total_gb || 24).toFixed(1)} GB`;
  const pct = g.vram_total_gb ? Math.min(100, (g.vram_used_gb / g.vram_total_gb) * 100) : 0;
  $('gpuVramBar').style.width = `${pct}%`;
  $('gpuModelSummary').textContent = g.worker_model ? `${g.worker_model === 'turbo' ? 'Turbo' : 'Original'} · BF16` : 'Idle';

  const warns = g.warnings || [];
  $('gpuWarnBadge').classList.toggle('hidden', warns.length === 0);
  const box = $('gpuWarningsBox');
  if (warns.length) {
    box.classList.remove('hidden');
    box.innerHTML = warns.map(w => `<div class="alert-warn">${esc(w)}</div>`).join('');
  } else {
    box.classList.add('hidden');
    box.innerHTML = '';
  }
}

function renderWorkflowStepper() {
  const el = $('workflowStepper');
  if (!el) return;
  if (localStorage.getItem('chatterbox_hide_stepper') === '1') {
    el.classList.add('hidden');
    return;
  }
  const p = state.activeProject;
  if (!p) {
    el.classList.add('hidden');
    return;
  }
  const totalCh = p.total_chapters || 0;
  const llmTagged = (p.chapters || []).filter(c => {
    const tb = String(c.tagged_by || '');
    return tb.startsWith('llm:') || tb === 'external_llm' || tb === 'manual' || tb === 'no_dialogue';
  }).length;
  const tagDone = totalCh > 0 && llmTagged >= totalCh;
  const genDone = totalCh > 0 && (p.done_chapters || 0) >= totalCh;
  const hasVoices = state.voices.length > 1;
  const nextStep = !tagDone ? 2 : (!hasVoices ? 3 : 4);

  el.classList.remove('hidden');
  el.innerHTML = `
    <button type="button" class="wf-step done" id="wfStep1" title="Book loaded">
      <span class="wf-step-num">✓</span><span>1. Book</span>
    </button>
    <span class="wf-arrow">›</span>
    <button type="button" class="wf-step ${tagDone ? 'done' : (nextStep === 2 ? 'active' : '')}" id="wfStep2" title="Tag dialogue speakers with Local or External LLM">
      <span class="wf-step-num">${tagDone ? '✓' : '2'}</span><span>Tag Dialogue · ${llmTagged}/${totalCh}</span>
    </button>
    <span class="wf-arrow">›</span>
    <button type="button" class="wf-step ${hasVoices ? 'done' : (nextStep === 3 ? 'active' : '')}" id="wfStep3" title="Review character voices & exclusions">
      <span class="wf-step-num">${hasVoices ? '✓' : '3'}</span><span>Cast Voices</span>
    </button>
    <span class="wf-arrow">›</span>
    <button type="button" class="wf-step ${genDone ? 'done' : (nextStep === 4 ? 'active' : '')}" id="wfStep4" title="Generate chapters & compile M4B">
      <span class="wf-step-num">${genDone ? '✓' : '4'}</span><span>Generate · ${p.done_chapters || 0}/${totalCh}</span>
    </button>
    <button type="button" class="btn btn-ghost btn-icon-sm wf-close" id="wfHideBtn" title="Hide workflow bar">×</button>
  `;
  $('wfStep1').onclick = openNewBookModal;
  $('wfStep2').onclick = () => openDirectorDrawer({ tab: 'script' });
  $('wfStep3').onclick = () => openDirectorDrawer({ tab: 'casting' });
  $('wfStep4').onclick = () => $('engineConfigBtn').click();
  $('wfHideBtn').onclick = () => {
    localStorage.setItem('chatterbox_hide_stepper', '1');
    el.classList.add('hidden');
  };
}

function renderChapters() {
  renderWorkflowStepper();
  const p = state.activeProject;
  const container = $('chapterListContainer');
  container.innerHTML = '';

  document.querySelectorAll('.filter-pill').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.filter === state.filter);
  });

  if (!p) {
    $('selectionSummary').textContent = '0 of 0 selected';
    container.innerHTML = `
      <div class="empty-guide">
        <div style="font-size:16px;font-weight:700;">Welcome to Chatterbox Audiobook Studio</div>
        <div style="font-size:12.5px;color:var(--muted-foreground);">Turn any EPUB into a studio-mastered, Full-Cast M4B audiobook in 3 simple steps:</div>
        <div class="empty-guide-steps">
          <div class="empty-guide-step"><strong>1. Upload EPUB</strong>Pick a book file to parse chapters automatically.</div>
          <div class="empty-guide-step"><strong>2. Tag &amp; Cast</strong>Use local Ollama or Gemini/ChatGPT to label speakers &amp; voices.</div>
          <div class="empty-guide-step"><strong>3. Generate M4B</strong>Synthesize on GPU with Whisper QA &amp; loudness mastering.</div>
        </div>
        <button type="button" class="btn btn-primary btn-lg" id="emptyUploadBtn" style="margin:4px auto 0;">+ Upload EPUB</button>
      </div>`;
    const ub = $('emptyUploadBtn');
    if (ub) ub.onclick = openNewBookModal;
    return;
  }

  const selectedCount = p.chapters.filter(c => c.selected).length;
  $('selectionSummary').textContent = `${selectedCount} of ${p.chapters.length} selected`;
  const allChk = $('selectAllCheckbox');
  allChk.checked = selectedCount === p.chapters.length && p.chapters.length > 0;
  allChk.indeterminate = selectedCount > 0 && selectedCount < p.chapters.length;

  // Prelude row
  if (!state.chapterSearch.trim()) {
    const pre = p.prelude;
    const preDur = fmtDuration(pre.duration_sec);
    const preRow = document.createElement('div');
    preRow.className = `chapter-row prelude-row ${pre.enabled ? '' : 'disabled'}`;
    preRow.innerHTML = `
      <div class="chapter-row-left">
        <input type="checkbox" class="checkbox prelude-chk" ${pre.enabled ? 'checked' : ''} title="Include Opening Credits Prelude" />
        <div class="chapter-info">
          <div class="chapter-title-line">
            <span class="chapter-title">${esc(pre.title)}</span>
            <span class="pill pill-muted">Prelude</span>
          </div>
          <div class="chapter-meta">${pre.enabled ? (preDur ? `Generated · ${preDur}` : 'Included before Chapter 1') : 'Disabled — toggle on to announce title, author & credits'}</div>
        </div>
      </div>
      <div class="chapter-row-right">
        ${pre.status === 'done' ? `<button class="btn btn-sm pill-primary play-pre-btn">Play</button>` : ''}
        <button class="btn btn-sm edit-pre-btn">Edit</button>
      </div>
    `;
    preRow.querySelector('.prelude-chk').onchange = async (e) => {
      pre.enabled = e.target.checked;
      await api(`/api/projects/${encodeURIComponent(p.id)}/prelude`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: pre.enabled, title: pre.title, text: pre.text }),
      });
      renderChapters();
      showToast(pre.enabled ? 'Opening Credits prelude enabled' : 'Prelude disabled');
    };
    preRow.querySelector('.edit-pre-btn').onclick = () => openBookSetup('prelude');
    const playPre = preRow.querySelector('.play-pre-btn');
    if (playPre) playPre.onclick = () => playAudio('prelude', pre.title);
    container.appendChild(preRow);
  }

  const q = state.chapterSearch.trim().toLowerCase();
  const visible = p.chapters.filter(c => {
    if (state.filter === 'pending' && c.status === 'done') return false;
    if (state.filter === 'done' && c.status !== 'done') return false;
    if (q && !c.title.toLowerCase().includes(q)) return false;
    return true;
  });

  if (!visible.length) {
    container.innerHTML += `<div style="padding:36px 16px;text-align:center;color:var(--muted-foreground);font-size:12.5px;">No chapters match the current filter.</div>`;
    return;
  }

  visible.forEach(c => {
    const isPlaying = state.playingTarget === c.index;
    const pct = c.total_chunks ? Math.round((c.done_chunks / c.total_chunks) * 100) : 0;
    const dur = fmtDuration(c.duration_sec);

    let badge = '';
    if (c.status === 'done') {
      badge = `<span class="pill pill-success">Generated</span>`;
    } else if (c.status === 'in_progress') {
      const tip = c.done_chunks >= c.total_chunks
        ? 'All segment indices have cached audio — click Resume Generation to assemble WAV, or ↻ to clear cache'
        : 'In progress — click Resume Generation to continue';
      badge = `
        <div style="display:flex;align-items:center;gap:8px;" title="${tip}">
          <div class="track hide-sm" style="width:76px;"><div class="fill fill-primary" style="width:${pct}%"></div></div>
          <span class="pill pill-primary font-mono tabular-nums">${c.done_chunks}/${c.total_chunks}</span>
        </div>`;
    } else {
      badge = `<span class="pill pill-muted">Pending</span>`;
    }

    const row = document.createElement('div');
    row.className = `chapter-row ${isPlaying ? 'playing' : ''}`;
    row.dataset.chapterIdx = String(c.index);
    const unitLabel = c.full_cast ? 'segments' : 'chunks';
    const qaBadge = c.qa_has_report
      ? `<button type="button" class="pill pill-btn ${c.qa_needs_review > 0 ? 'pill-warning' : 'pill-success'} qa-open-btn" title="Open QA Inspector for this chapter">${c.qa_needs_review > 0 ? `⚠ ${c.qa_needs_review} QA` : '✓ QA'}</button>`
      : '';
    row.innerHTML = `
      <div class="chapter-row-left">
        <input type="checkbox" class="checkbox chap-chk" ${c.selected ? 'checked' : ''} />
        <span class="chapter-num font-mono tabular-nums">${String(c.index + 1).padStart(2, '0')}</span>
        <div class="chapter-info">
          <div class="chapter-title-line">
            <span class="chapter-title">${esc(c.title)}</span>
            ${c.edited ? `<span class="pill pill-warning" style="font-size:10.5px;">Edited</span>` : ''}
          </div>
          <div class="chapter-meta font-mono tabular-nums">${c.total_chunks} ${unitLabel} · ${c.word_count.toLocaleString()} words${dur ? ` · ${dur}` : ''}</div>
        </div>
      </div>
      <div class="chapter-row-right">
        ${qaBadge}
        ${isVerifiedFullCast(c) ? `
          <button type="button" class="pill pill-btn ${c.full_cast ? 'pill-primary' : 'pill-muted'} fc-toggle-btn" title="${c.full_cast ? 'Full-Cast ON for this chapter (click to switch to Solo)' : 'Solo mode for this chapter (click to enable Full-Cast)'}">
            ${c.full_cast ? '🎭 Full-Cast' : 'Solo'}
          </button>` : ''}
        <span class="chap-status-slot">${badge}</span>
        <div style="display:flex;align-items:center;gap:4px;">
          ${c.status === 'done' ? `
            <button type="button" class="btn btn-icon-sm play-btn ${isPlaying ? 'btn-primary' : 'pill-primary'}" title="Listen to Chapter">
              <svg width="13" height="13" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
            </button>` : `<div style="width:28px;"></div>`}
          ${(c.status === 'done' || c.status === 'in_progress') ? `
            <button type="button" class="btn btn-ghost btn-icon-sm regen-ch-btn" title="Reset chapter audio / cache to regenerate">
              <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M16.023 9.348h4.992v-.001M2.985 19.644v-4.992m0 0h4.992m-4.993 0l3.181 3.183a8.25 8.25 0 0013.803-3.7M4.031 9.865a8.25 8.25 0 0113.803-3.7l3.181 3.182"/></svg>
            </button>` : `<div style="width:28px;"></div>`}
          <button type="button" class="btn btn-ghost btn-icon-sm edit-btn" title="Edit Chapter Text & Title">
            <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M16.862 4.487l1.687-1.688a1.875 1.875 0 112.652 2.652L6.832 19.82a4.5 4.5 0 01-1.897 1.13l-2.685.8.8-2.685a4.5 4.5 0 011.13-1.897L16.863 4.487z"/></svg>
          </button>
        </div>
      </div>
    `;
    row.querySelector('.chap-chk').onchange = async (e) => {
      c.selected = e.target.checked;
      await persistSelection();
      renderChapters();
      renderDock();
    };
    const pb = row.querySelector('.play-btn');
    if (pb) pb.onclick = () => playAudio(c.index, c.title);
    const qaBtn = row.querySelector('.qa-open-btn');
    if (qaBtn) {
      qaBtn.onclick = (e) => {
        e.stopPropagation();
        if (typeof openDirectorDrawer === 'function') {
          openDirectorDrawer({ tab: 'qa', chapterIdx: c.index });
        }
      };
    }
    const regenBtn = row.querySelector('.regen-ch-btn');
    if (regenBtn) {
      regenBtn.onclick = (e) => {
        e.stopPropagation();
        openResetChapterModal(c);
      };
    }
    const fcBtn = row.querySelector('.fc-toggle-btn');
    if (fcBtn) {
      fcBtn.onclick = async (e) => {
        e.stopPropagation();
        const p = state.activeProject;
        if (!p) return;
        if (p.full_cast_enabled === false) {
          showToast('Global Full-Cast is OFF in Engine Settings — enable it first.', 'warning');
          return;
        }
        const dis = new Set(p.disabled_full_cast || []);
        if (dis.has(c.title)) dis.delete(c.title);
        else dis.add(c.title);
        await saveProjectEngineSettings({ disabled_full_cast: Array.from(dis) });
        renderChapters();
        renderDock();
      };
    }
    row.querySelector('.edit-btn').onclick = () => openChapterEditor(c.index);
    container.appendChild(row);
  });
}

function openResetChapterModal(chapter) {
  const p = state.activeProject;
  if (!p) return;
  openModal(
    'Reset Chapter Audio',
    `
      <div style="display:flex;flex-direction:column;gap:12px;font-size:12.5px;line-height:1.5;">
        <p style="margin:0;">Remove generated audio for <strong>${esc(chapter.title)}</strong> so it becomes pending again?</p>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;color:var(--muted-foreground);">
          <input id="resetClearSegChk" type="checkbox" class="checkbox" />
          <span>Also clear cached segments/chunks (full re-synthesis)</span>
        </label>
      </div>
    `,
    `<button id="rcCancel" class="btn">Cancel</button><button id="rcConfirm" class="btn btn-danger">Reset Audio</button>`
  );
  $('rcCancel').onclick = closeModal;
  $('rcConfirm').onclick = async () => {
    const clearSegs = $('resetClearSegChk').checked;
    try {
      await api(`/api/projects/${encodeURIComponent(p.id)}/chapters/${chapter.index}/audio?clear_segments=${clearSegs ? 'true' : 'false'}`, {
        method: 'DELETE',
      });
      closeModal();
      await refreshProjects();
      await selectProject(p.id);
      showToast(`Reset audio for "${chapter.title}"`);
    } catch (e) {
      showToast(e.message, 'error');
    }
  };
}

function updateChapterRowProgress(chapterIdx, doneChunks, totalChunks) {
  const row = document.querySelector(`.chapter-row[data-chapter-idx="${chapterIdx}"]`);
  if (!row) return;
  const slot = row.querySelector('.chap-status-slot');
  if (!slot) return;
  const pct = totalChunks ? Math.min(100, Math.round((doneChunks / totalChunks) * 100)) : 0;
  slot.innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;">
      <div class="track hide-sm" style="width:76px;"><div class="fill fill-primary" style="width:${pct}%"></div></div>
      <span class="pill pill-primary font-mono tabular-nums">${doneChunks}/${totalChunks}</span>
    </div>`;
}

async function persistSelection() {
  const p = state.activeProject;
  if (!p) return;
  const indices = p.chapters.filter(c => c.selected).map(c => c.index);
  await api(`/api/projects/${encodeURIComponent(p.id)}/chapters/selection`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ selected_indices: indices }),
  });
}

let _elapsedTimerId = null;
let _elapsedAnchorMs = null;

function _syncElapsedTimer(active, elapsedSec) {
  if (active) {
    if (elapsedSec != null && Number.isFinite(elapsedSec)) {
      _elapsedAnchorMs = Date.now() - elapsedSec * 1000;
    } else if (_elapsedAnchorMs == null) {
      _elapsedAnchorMs = Date.now();
    }
    if (!_elapsedTimerId) {
      _elapsedTimerId = setInterval(() => {
        if (state.job.status === 'idle') {
          _syncElapsedTimer(false);
          return;
        }
        const el = $('activeTelemetry');
        if (el && _elapsedAnchorMs != null && state.job.status !== 'compiling') {
          const sec = (Date.now() - _elapsedAnchorMs) / 1000;
          el.textContent = _formatActiveTelemetry(state.job, sec);
        }
      }, 1000);
    }
  } else {
    if (_elapsedTimerId) {
      clearInterval(_elapsedTimerId);
      _elapsedTimerId = null;
    }
    _elapsedAnchorMs = null;
  }
}

function _formatActiveTelemetry(j, elapsedSecOverride) {
  const sec = elapsedSecOverride != null ? elapsedSecOverride : (j.elapsed_sec || 0);
  const elapsedStr = fmtDuration(sec) || '00:00';
  const modeTag = j.full_cast ? '🎭 Full-Cast' : 'Solo';
  const speed = j.rate_per_min > 0 ? ` · ${j.rate_per_min} seg/min` : '';
  const stage = j.stage ? ` · ${j.stage}` : '';
  const model = j.model_type === 'turbo' ? 'Turbo BF16' : 'Original';
  return `Elapsed ${elapsedStr} · ETA ${j.eta || 'Estimating...'}${speed} · ${j.active_workers || 1}w · ${modeTag} · ${model}${stage}`;
}

const PROFILE_LABELS = {
  eco: 'Eco · 1w',
  fast_quality: 'Fast Quality · 3w',
  express: 'Express (Turbo) · 3w',
};

function _projectProfile(p) {
  if (!p) return 'fast_quality';
  if (p.performance_profile && PROFILE_LABELS[p.performance_profile]) return p.performance_profile;
  if (p.model_type === 'turbo') return 'express';
  return (p.num_workers || 3) <= 1 ? 'eco' : 'fast_quality';
}

function renderDock() {
  const p = state.activeProject;
  const busy = state.job.status !== 'idle';
  $('dockIdle').classList.toggle('hidden', busy);
  $('dockActive').classList.toggle('hidden', !busy);

  if (busy) {
    const j = state.job;
    _syncElapsedTimer(true, j.elapsed_sec);
    if (j.status === 'compiling') {
      $('activeStageTitle').textContent = `Compiling M4B (${j.project || ''})`;
      $('activeChunkBadge').textContent = `${j.m4b_pct || 0}%`;
      $('activeTelemetry').textContent = `FFmpeg AAC encoding · ${j.m4b_elapsed || '00:00'} / ${j.m4b_total || '00:00'}`;
      $('jobProgressLabel').textContent = 'M4B Encoding';
      $('jobPctText').textContent = `${Math.round(j.m4b_pct || 0)}%`;
      $('jobPctBar').style.width = `${j.m4b_pct || 0}%`;
    } else {
      $('activeStageTitle').textContent = j.current_chapter || 'Initializing…';
      $('activeChunkBadge').textContent = `${j.current_chunk || 0} / ${j.total_chunks || 0}`;
      const sec = _elapsedAnchorMs != null ? (Date.now() - _elapsedAnchorMs) / 1000 : (j.elapsed_sec || 0);
      $('activeTelemetry').textContent = _formatActiveTelemetry(j, sec);
      $('jobProgressLabel').textContent = j.stage ? `Current Job · ${j.stage}` : 'Current Job';
      $('jobPctText').textContent = `${Math.round(j.job_pct || 0)}%`;
      $('jobPctBar').style.width = `${j.job_pct || 0}%`;
    }
    $('bookPctText').textContent = `${Math.round(j.book_pct || 0)}%`;
    $('bookPctBar').style.width = `${j.book_pct || 0}%`;
    $('pauseAfterChLabel').textContent = j.pause_after_chapter ? 'Pausing After Ch…' : 'Pause After Ch';
    return;
  }
  _syncElapsedTimer(false);

  if (!p) {
    $('dockVoiceName').textContent = 'Default Voice';
    $('dockEngineMeta').textContent = 'No project loaded';
    $('dockReadyPrimary').textContent = 'Select a project';
    $('dockReadySub').textContent = '';
    $('startGenBtn').disabled = true;
    return;
  }

  $('dockVoiceName').textContent = p.voice.replace(/\.(mp3|wav)$/i, '');
  const prof = _projectProfile(p);
  $('dockEngineMeta').textContent = PROFILE_LABELS[prof] || `${p.model_type === 'turbo' ? 'Turbo 350M' : 'Original 500M'} · ${p.num_workers}w`;

  if (state.voices.length) $('engineVoiceSelect').value = p.voice;
  if ($('engineModeSelect')) $('engineModeSelect').value = p.mode;
  if ($('engineWorkersSlider')) $('engineWorkersSlider').value = p.num_workers;
  $('autoCompileChk').checked = !!p.auto_compile;
  if ($('fullCastChk')) $('fullCastChk').checked = p.full_cast_enabled !== false;
  if ($('engineQaModeSelect')) $('engineQaModeSelect').value = p.qa_mode || 'fast';
  if ($('masteringChk')) $('masteringChk').checked = p.mastering !== false;
  document.querySelectorAll('.profile-card').forEach(b => b.classList.toggle('active', b.dataset.profile === prof));

  const pendingSel = p.chapters.filter(c => c.selected && c.status !== 'done');
  const preludePending = p.prelude.enabled && p.prelude.status !== 'done';
  const totalQueued = pendingSel.length + (preludePending ? 1 : 0);

  if (totalQueued === 0) {
    $('dockReadyPrimary').textContent = 'All selected chapters generated';
    $('dockReadySub').textContent = 'Ready to compile M4B or select pending chapters';
    $('startGenLabel').textContent = 'Generate Selected';
    $('startGenBtn').disabled = true;
  } else {
    $('startGenBtn').disabled = false;
    const inProg = pendingSel.find(c => c.status === 'in_progress');
    $('dockReadyPrimary').textContent = `${totalQueued} item${totalQueued > 1 ? 's' : ''} queued`;
    if (inProg) {
      $('dockReadySub').textContent = `Resumes "${inProg.title}" at ${inProg.done_chunks}/${inProg.total_chunks}`;
      $('startGenLabel').textContent = 'Resume Generation';
    } else {
      const chunkSum = pendingSel.reduce((s, c) => s + c.total_chunks, 0);
      const fcCount = pendingSel.filter(c => c.full_cast).length;
      const modeTag = fcCount === pendingSel.length && fcCount > 0
        ? 'Full-Cast'
        : (fcCount === 0 ? 'Solo' : `Mixed ${fcCount}/${pendingSel.length}`);
      const unitWord = fcCount === pendingSel.length && fcCount > 0 ? 'segments' : 'chunks';
      $('dockReadySub').textContent = `${chunkSum} ${unitWord} · ${modeTag}`;
      $('startGenLabel').textContent = `Generate (${totalQueued} · ${modeTag})`;
    }
  }
}

function renderLogs() {
  $('logDrawer').classList.toggle('hidden', !state.logsOpen);
  $('logEntries').innerHTML = (state.job.logs || []).map(l => `<div>${esc(l)}</div>`).join('');
}

function renderAll() {
  renderSidebar();
  renderHeader();
  renderGpu();
  renderChapters();
  renderDock();
  renderLogs();
}

// --- Real Audio Preview Bar ---
function playAudio(target, title) {
  const p = state.activeProject;
  if (!p) return;
  const audio = $('audioElement');
  if (state.playingTarget === target && audio.src) {
    if (audio.paused) audio.play();
    else audio.pause();
    return;
  }
  state.playingTarget = target;
  $('audioPlayerBar').classList.remove('hidden');
  $('audioTrackTitle').textContent = title;
  audio.src = `/api/projects/${encodeURIComponent(p.id)}/audio/${encodeURIComponent(target)}?t=${Date.now()}`;
  audio.playbackRate = state.audioSpeeds[state.audioSpeedIdx];
  audio.play().catch(e => showToast(`Playback error: ${e.message}`, 'error'));
  renderChapters();
}

function syncAudioBarUI() {
  const audio = $('audioElement');
  $('audioPlayIcon').classList.toggle('hidden', !audio.paused);
  $('audioPauseIcon').classList.toggle('hidden', audio.paused);
  const cur = fmtDuration(audio.currentTime) || '00:00';
  const tot = fmtDuration(audio.duration) || '00:00';
  $('audioTimeReadout').textContent = `${cur} / ${tot}`;
  if (audio.duration > 0) {
    $('audioScrubber').value = (audio.currentTime / audio.duration) * 100;
  }
}

$('audioElement').addEventListener('play', syncAudioBarUI);
$('audioElement').addEventListener('pause', syncAudioBarUI);
$('audioElement').addEventListener('timeupdate', syncAudioBarUI);
$('audioElement').addEventListener('loadedmetadata', syncAudioBarUI);
$('audioPlayPauseBtn').onclick = () => {
  const a = $('audioElement');
  if (a.paused) a.play(); else a.pause();
};
$('audioScrubber').oninput = (e) => {
  const a = $('audioElement');
  if (a.duration > 0) a.currentTime = (parseFloat(e.target.value) / 100) * a.duration;
};
$('audioSpeedBtn').onclick = () => {
  state.audioSpeedIdx = (state.audioSpeedIdx + 1) % state.audioSpeeds.length;
  const spd = state.audioSpeeds[state.audioSpeedIdx];
  $('audioElement').playbackRate = spd;
  $('audioSpeedBtn').textContent = `${spd.toFixed(2).replace(/\.00$/, '.0')}x`;
};
$('closeAudioBarBtn').onclick = () => {
  const a = $('audioElement');
  a.pause();
  a.removeAttribute('src');
  state.playingTarget = null;
  $('audioPlayerBar').classList.add('hidden');
  renderChapters();
};
function stepAudio(dir) {
  const p = state.activeProject;
  if (!p) return;
  const done = p.chapters.filter(c => c.status === 'done');
  if (!done.length) return;
  const idx = done.findIndex(c => c.index === state.playingTarget);
  const next = done[(idx + dir + done.length) % done.length];
  playAudio(next.index, next.title);
}
$('audioPrevBtn').onclick = () => stepAudio(-1);
$('audioNextBtn').onclick = () => stepAudio(1);

// --- Drawers ---
function openDrawer(title, subtitle, bodyHtml, footerHtml, opts = {}) {
  $('drawerTitle').textContent = title;
  $('drawerSubtitle').textContent = subtitle;
  const drawer = $('rightDrawer');
  const body = $('drawerBody');
  drawer.classList.toggle('drawer-wide', !!opts.wide);
  body.classList.toggle('drawer-body-flex', !!opts.flexBody);
  body.innerHTML = bodyHtml;
  $('drawerFooter').innerHTML = footerHtml;
  $('drawerBackdrop').classList.remove('hidden');
  drawer.classList.remove('hidden');
}

function closeDrawer() {
  $('drawerBackdrop').classList.add('hidden');
  $('rightDrawer').classList.add('hidden');
  $('rightDrawer').classList.remove('drawer-wide');
  $('drawerBody').classList.remove('drawer-body-flex');
}

async function openChapterEditor(chapIdx) {
  const p = state.activeProject;
  if (!p) return;
  try {
    const ch = await api(`/api/projects/${encodeURIComponent(p.id)}/chapters/${chapIdx}`);
    openDrawer(
      'Edit Chapter',
      `Chapter ${ch.index + 1} · Clean footnotes or typos before synthesis`,
      `
        <div style="display:flex;flex-direction:column;gap:14px;flex:1;min-height:0;">
          <div>
            <label style="font-size:12px;color:var(--muted-foreground);display:block;margin-bottom:5px;">Chapter Title</label>
            <input id="editChapTitle" type="text" value="${esc(ch.title)}" class="input" />
          </div>
          <div style="display:flex;flex-direction:column;flex:1;min-height:0;">
            <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted-foreground);margin-bottom:5px;">
              <span>Chapter Text</span>
              <span id="editWordCount" class="font-mono tabular-nums">${ch.word_count.toLocaleString()} words</span>
            </div>
            <textarea id="editChapText" class="textarea textarea-fill custom-scroll">${esc(ch.text)}</textarea>
          </div>
        </div>
      `,
      `
        <button id="cancelEditChap" class="btn">Cancel</button>
        <button id="saveEditChap" class="btn btn-primary">Save Chapter</button>
      `,
      { wide: true, flexBody: true }
    );
    $('editChapText').oninput = (e) => {
      const w = e.target.value.trim() ? e.target.value.trim().split(/\s+/).length : 0;
      $('editWordCount').textContent = `${w.toLocaleString()} words`;
    };
    $('cancelEditChap').onclick = closeDrawer;
    $('saveEditChap').onclick = async () => {
      await api(`/api/projects/${encodeURIComponent(p.id)}/chapters/${chapIdx}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: $('editChapTitle').value, text: $('editChapText').value }),
      });
      closeDrawer();
      await selectProject(p.id);
      showToast('Chapter edits saved');
    };
  } catch (e) {
    showToast(e.message, 'error');
  }
}

function openBookSetup(tab = state.bookSetupTab) {
  const p = state.activeProject;
  if (!p) { showToast('Select a project first', 'warning'); return; }
  state.bookSetupTab = tab;
  const tabs = [
    { id: 'dictionary', label: 'Dictionary' },
    { id: 'pacing', label: 'Pacing' },
    { id: 'prelude', label: 'Prelude' },
    { id: 'metadata', label: 'M4B Metadata' },
  ];

  let body = '';
  if (tab === 'dictionary') {
    const rows = (p.dictionary?.length ? p.dictionary : [['', '']]).map(([w, pr]) => `
      <div class="dict-row" style="display:flex;align-items:center;gap:8px;">
        <input type="text" value="${esc(w)}" placeholder="Original word" class="input dict-orig" style="flex:1;" />
        <span style="color:var(--muted-foreground);">→</span>
        <input type="text" value="${esc(pr)}" placeholder="Pronunciation" class="input dict-pron" style="flex:1;" />
        <button type="button" class="btn btn-ghost btn-icon-sm rm-dict">×</button>
      </div>
    `).join('');
    body = `
      <div style="display:flex;flex-direction:column;gap:12px;">
        <p style="margin:0;font-size:12px;color:var(--muted-foreground);">Replace words the AI mispronounces across <strong>${esc(p.title)}</strong>.</p>
        <div id="dictRows" style="display:flex;flex-direction:column;gap:8px;">${rows}</div>
        <button id="addDictRowBtn" class="btn" style="border-style:dashed;color:var(--link);">+ Add Pronunciation Entry</button>
      </div>`;
  } else if (tab === 'pacing') {
    const pc = p.pacing;
    body = `
      <div style="display:flex;flex-direction:column;gap:16px;">
        <p style="margin:0;font-size:12px;color:var(--muted-foreground);">Adjust narration tempo and silence gaps inserted between titles, sentences, and chapters.</p>
        <div>
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;"><span>Speech Speed</span><strong id="valSpeed" class="font-mono">${pc.speed.toFixed(1)}x</strong></div>
          <input id="inSpeed" type="range" min="0.8" max="1.5" step="0.1" value="${pc.speed}" class="range" />
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;"><span>Sentence / Chunk Pause</span><strong id="valChunkP" class="font-mono">${pc.chunk_pause} ms</strong></div>
          <input id="inChunkP" type="range" min="0" max="2000" step="100" value="${pc.chunk_pause}" class="range" />
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;"><span>Title Pause</span><strong id="valTitleP" class="font-mono">${pc.title_pause} ms</strong></div>
          <input id="inTitleP" type="range" min="0" max="5000" step="500" value="${pc.title_pause}" class="range" />
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;"><span>Chapter End Pause</span><strong id="valChapP" class="font-mono">${pc.chapter_pause} ms</strong></div>
          <input id="inChapP" type="range" min="0" max="5000" step="500" value="${pc.chapter_pause}" class="range" />
        </div>
      </div>`;
  } else if (tab === 'prelude') {
    const pre = p.prelude;
    body = `
      <div style="display:flex;flex-direction:column;gap:14px;">
        <label style="display:flex;align-items:center;justify-content:space-between;padding:12px;border-radius:10px;border:1px solid var(--border);background:var(--background);cursor:pointer;">
          <div>
            <div style="font-size:12.5px;font-weight:600;">Include Opening Credits Prelude</div>
            <div style="font-size:11.5px;color:var(--muted-foreground);">Spoken intro chapter before Chapter 1</div>
          </div>
          <input id="inPreEnabled" type="checkbox" class="checkbox" ${pre.enabled ? 'checked' : ''} />
        </label>
        <div>
          <label style="font-size:12px;color:var(--muted-foreground);display:block;margin-bottom:5px;">Prelude Chapter Name</label>
          <input id="inPreTitle" type="text" value="${esc(pre.title)}" class="input" />
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <label style="font-size:12px;color:var(--muted-foreground);">Prelude Script</label>
            <button id="resetPreludeBtn" class="btn-link">Reset Default</button>
          </div>
          <textarea id="inPreText" rows="5" class="textarea">${esc(pre.text)}</textarea>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
            ${['{title}', '{author}', '{voice}', '{year}'].map(t => `<button type="button" data-tok="${t}" class="btn btn-sm font-mono tok-btn">${t}</button>`).join('')}
          </div>
        </div>
      </div>`;
  } else {
    body = `
      <div style="display:flex;flex-direction:column;gap:14px;">
        <p style="margin:0;font-size:12px;color:var(--muted-foreground);">Metadata tags embedded in the compiled <code>.m4b</code> audiobook.</p>
        <div>
          <label style="font-size:12px;color:var(--muted-foreground);display:block;margin-bottom:5px;">Audiobook Title</label>
          <input id="inMetaTitle" type="text" value="${esc(p.title)}" class="input" />
        </div>
        <div>
          <label style="font-size:12px;color:var(--muted-foreground);display:block;margin-bottom:5px;">Author</label>
          <input id="inMetaAuthor" type="text" value="${esc(p.author)}" class="input" />
        </div>
      </div>`;
  }

  const nav = `
    <div class="setup-tabs">
      ${tabs.map(t => `<button data-tab="${t.id}" class="setup-tab ${t.id === tab ? 'active' : ''}">${t.label}</button>`).join('')}
    </div>
    ${body}
  `;

  openDrawer(
    'Book Setup',
    `${p.title} · Saved per project`,
    nav,
    `<button id="closeSetupBtn" class="btn">Close</button><button id="saveSetupBtn" class="btn btn-primary">Save Settings</button>`
  );

  document.querySelectorAll('.setup-tab').forEach(b => b.onclick = () => openBookSetup(b.dataset.tab));
  if (tab === 'dictionary') {
    $('addDictRowBtn').onclick = () => {
      const div = document.createElement('div');
      div.className = 'dict-row';
      div.style = 'display:flex;align-items:center;gap:8px;';
      div.innerHTML = `<input type="text" placeholder="Original word" class="input dict-orig" style="flex:1;" /><span style="color:var(--muted-foreground);">→</span><input type="text" placeholder="Pronunciation" class="input dict-pron" style="flex:1;" /><button type="button" class="btn btn-ghost btn-icon-sm rm-dict">×</button>`;
      div.querySelector('.rm-dict').onclick = () => div.remove();
      $('dictRows').appendChild(div);
    };
    document.querySelectorAll('.rm-dict').forEach(b => b.onclick = () => b.closest('.dict-row').remove());
  } else if (tab === 'pacing') {
    $('inSpeed').oninput = e => $('valSpeed').textContent = `${parseFloat(e.target.value).toFixed(1)}x`;
    $('inChunkP').oninput = e => $('valChunkP').textContent = `${e.target.value} ms`;
    $('inTitleP').oninput = e => $('valTitleP').textContent = `${e.target.value} ms`;
    $('inChapP').oninput = e => $('valChapP').textContent = `${e.target.value} ms`;
  } else if (tab === 'prelude') {
    $('resetPreludeBtn').onclick = async () => {
      const res = await api(`/api/projects/${encodeURIComponent(p.id)}/prelude/reset`, { method: 'POST' });
      $('inPreEnabled').checked = res.enabled;
      $('inPreTitle').value = res.title;
      $('inPreText').value = res.text;
      autoResizeTextarea($('inPreText'), { minHeight: 110, maxHeight: 300 });
      await selectProject(p.id);
      showToast('Prelude reset to default template');
    };
    const preTa = $('inPreText');
    if (preTa) {
      preTa.classList.add('textarea-autogrow');
      preTa.oninput = () => autoResizeTextarea(preTa, { minHeight: 110, maxHeight: 300 });
      requestAnimationFrame(() => autoResizeTextarea(preTa, { minHeight: 110, maxHeight: 300 }));
    }
    document.querySelectorAll('.tok-btn').forEach(b => b.onclick = () => {
      preTa.value += ' ' + b.dataset.tok;
      autoResizeTextarea(preTa, { minHeight: 110, maxHeight: 300 });
    });
  }

  $('closeSetupBtn').onclick = closeDrawer;
  $('saveSetupBtn').onclick = async () => {
    try {
      if (tab === 'dictionary') {
        const rows = Array.from(document.querySelectorAll('.dict-row')).map(r => [
          r.querySelector('.dict-orig').value.trim(),
          r.querySelector('.dict-pron').value.trim(),
        ]);
        await api(`/api/projects/${encodeURIComponent(p.id)}/dictionary`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rows }),
        });
      } else if (tab === 'pacing') {
        await api(`/api/projects/${encodeURIComponent(p.id)}/pacing`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            speed: parseFloat($('inSpeed').value),
            chunk_pause: parseFloat($('inChunkP').value),
            title_pause: parseFloat($('inTitleP').value),
            chapter_pause: parseFloat($('inChapP').value),
          }),
        });
      } else if (tab === 'prelude') {
        await api(`/api/projects/${encodeURIComponent(p.id)}/prelude`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            enabled: $('inPreEnabled').checked,
            title: $('inPreTitle').value,
            text: $('inPreText').value,
          }),
        });
      } else {
        await api(`/api/projects/${encodeURIComponent(p.id)}/settings`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ m4b_title: $('inMetaTitle').value, m4b_author: $('inMetaAuthor').value }),
        });
      }
      await refreshProjects();
      await selectProject(p.id);
      showToast('Settings saved');
    } catch (e) {
      showToast(e.message, 'error');
    }
  };
}

// Voice Studio drawer moved to static/voice_studio.js (openVoiceStudio).

// --- Modals ---
function openModal(title, bodyHtml, footerHtml) {
  $('modalTitle').textContent = title;
  $('modalBody').innerHTML = bodyHtml;
  $('modalFooter').innerHTML = footerHtml;
  $('modalOverlay').classList.remove('hidden');
}
function closeModal() { $('modalOverlay').classList.add('hidden'); }

function openNewBookModal() {
  openModal(
    'Start New Audiobook Project',
    `
      <div style="display:flex;flex-direction:column;gap:12px;">
        <div id="epubDropzone" class="dropzone">
          <div style="font-size:12.5px;font-weight:600;margin-bottom:4px;">Drop an .epub file here or click to browse</div>
          <div id="epubFileLabel" style="font-size:11.5px;color:var(--muted-foreground);">Chapters, title, and author are extracted and cached automatically</div>
          <input id="epubFileInput" type="file" accept=".epub" class="hidden" />
        </div>
      </div>
    `,
    `<button id="mCancel" class="btn">Cancel</button><button id="mCreate" class="btn btn-primary" disabled>Create Project</button>`
  );
  let chosenFile = null;
  const dz = $('epubDropzone');
  const fi = $('epubFileInput');
  const pickFile = (f) => {
    if (!f) return;
    chosenFile = f;
    $('epubFileLabel').textContent = `Selected: ${f.name}`;
    $('mCreate').disabled = false;
  };
  dz.onclick = () => fi.click();
  fi.onchange = () => pickFile(fi.files[0]);
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('dragover'); };
  dz.ondragleave = () => dz.classList.remove('dragover');
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('dragover'); pickFile(e.dataTransfer.files[0]); };

  $('mCancel').onclick = closeModal;
  $('mCreate').onclick = async () => {
    if (!chosenFile) return;
    $('mCreate').disabled = true;
    $('mCreate').textContent = 'Parsing EPUB…';
    try {
      const fd = new FormData();
      fd.append('file', chosenFile);
      const created = await api('/api/projects', { method: 'POST', body: fd });
      closeModal();
      await refreshProjects();
      await selectProject(created.id);
      showToast(`Created "${created.title}"`);
    } catch (e) {
      showToast(e.message, 'error');
      $('mCreate').disabled = false;
      $('mCreate').textContent = 'Create Project';
    }
  };
}

async function saveProjectEngineSettings(patch) {
  const p = state.activeProject;
  if (!p) return;
  state.activeProject = await api(`/api/projects/${encodeURIComponent(p.id)}/settings`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  renderHeader();
  renderDock();
}

// --- Popovers & Global Controls ---
function closePopovers(except = null) {
  ['gpuPopover', 'projectMenu', 'enginePopover'].forEach(id => {
    if (id !== except) $(id).classList.add('hidden');
  });
}

$('gpuStatusBtn').onclick = (e) => { e.stopPropagation(); closePopovers('gpuPopover'); $('gpuPopover').classList.toggle('hidden'); refreshGpuStatus(); };
$('projectMenuBtn').onclick = (e) => { e.stopPropagation(); closePopovers('projectMenu'); $('projectMenu').classList.toggle('hidden'); };
$('engineConfigBtn').onclick = (e) => { e.stopPropagation(); closePopovers('enginePopover'); $('enginePopover').classList.toggle('hidden'); };
document.addEventListener('click', (e) => {
  if (!e.target.closest('#gpuPopover') && !e.target.closest('#enginePopover') && !e.target.closest('#projectMenu')) closePopovers();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { closePopovers(); closeDrawer(); closeModal(); }
});

$('toggleSidebarBtn').onclick = () => {
  state.sidebarOpen = !state.sidebarOpen;
  $('librarySidebar').classList.toggle('hidden', !state.sidebarOpen);
};
$('newBookBtn').onclick = openNewBookModal;
$('refreshProjectsBtn').onclick = async () => { await refreshProjects(); showToast('Library refreshed'); };
$('projectSearchInput').oninput = (e) => { state.projectSearch = e.target.value; renderSidebar(); };
$('chapterSearchInput').oninput = (e) => { state.chapterSearch = e.target.value; renderChapters(); };
document.querySelectorAll('.filter-pill').forEach(b => {
  b.onclick = () => { state.filter = b.dataset.filter; renderChapters(); };
});
$('selectAllCheckbox').onchange = async (e) => {
  if (!state.activeProject) return;
  state.activeProject.chapters.forEach(c => { c.selected = e.target.checked; });
  await persistSelection();
  renderChapters();
  renderDock();
};
$('selectPendingBtn').onclick = async () => {
  if (!state.activeProject) return;
  state.activeProject.chapters.forEach(c => { c.selected = c.status !== 'done'; });
  await persistSelection();
  renderChapters();
  renderDock();
};

$('openBookSetupBtn').onclick = () => openBookSetup(state.bookSetupTab);
$('openDirectorBtn').onclick = () => openDirectorDrawer();
$('openVoicesBtn').onclick = () => openVoiceStudio();
$('manageVoicesLink').onclick = () => { closePopovers(); openVoiceStudio(); };
$('closeDrawerBtn').onclick = closeDrawer;
$('drawerBackdrop').onclick = closeDrawer;
$('closeModalBtn').onclick = closeModal;
$('modalOverlay').onclick = (e) => { if (e.target === $('modalOverlay')) closeModal(); };

$('engineVoiceSelect').onchange = (e) => saveProjectEngineSettings({ voice: e.target.value });
if ($('engineModeSelect')) $('engineModeSelect').onchange = (e) => saveProjectEngineSettings({ mode: e.target.value });
if ($('engineWorkersSlider')) {
  $('engineWorkersSlider').oninput = (e) => {
    if (!state.activeProject) return;
    state.activeProject.num_workers = parseInt(e.target.value, 10);
    renderDock();
  };
  $('engineWorkersSlider').onchange = (e) => saveProjectEngineSettings({ num_workers: parseInt(e.target.value, 10) });
}
$('autoCompileChk').onchange = (e) => saveProjectEngineSettings({ auto_compile: e.target.checked });
if ($('fullCastChk')) {
  $('fullCastChk').onchange = async (e) => {
    await saveProjectEngineSettings({ full_cast_enabled: e.target.checked });
    renderChapters();
    renderDock();
  };
}
if ($('engineQaModeSelect')) {
  $('engineQaModeSelect').onchange = (e) => saveProjectEngineSettings({ qa_mode: e.target.value });
}
if ($('masteringChk')) {
  $('masteringChk').onchange = (e) => saveProjectEngineSettings({ mastering: e.target.checked });
}
document.querySelectorAll('.profile-card').forEach(b => {
  b.onclick = () => saveProjectEngineSettings({ performance_profile: b.dataset.profile });
});

$('unloadVramBtn').onclick = async () => {
  try {
    const res = await api('/api/gpu/unload', { method: 'POST' });
    state.gpu = res.gpu;
    renderGpu();
    closePopovers();
    showToast(res.message);
  } catch (e) {
    showToast(e.message, 'error');
  }
};

async function triggerM4bCompile(forceRecompile = false) {
  const p = state.activeProject;
  if (!p) return;
  if (p.has_m4b && !forceRecompile) {
    window.location.href = `/api/projects/${encodeURIComponent(p.id)}/m4b`;
    return;
  }
  try {
    await api(`/api/projects/${encodeURIComponent(p.id)}/compile-m4b`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ m4b_title: p.title, m4b_author: p.author }),
    });
    showToast('Started M4B compilation');
  } catch (e) {
    showToast(e.message, 'error');
  }
}

$('compileM4bBtn').onclick = () => triggerM4bCompile(false);

document.querySelectorAll('#projectMenu button').forEach(b => {
  b.onclick = async () => {
    const act = b.dataset.action;
    const p = state.activeProject;
    closePopovers();
    if (!p) return;
    try {
      if (act === 'open-folder') {
        await api(`/api/projects/${encodeURIComponent(p.id)}/open-folder`, { method: 'POST' });
      } else if (act === 'recompile') {
        await triggerM4bCompile(true);
      } else if (act === 'clear-temp') {
        const res = await api(`/api/projects/${encodeURIComponent(p.id)}/clear-temp`, { method: 'POST' });
        await selectProject(p.id);
        await refreshProjects();
        showToast(`Cleared ${res.removed} temporary audio file(s)`);
      } else if (act === 'rename') {
        openModal(
          'Rename Project',
          `<input id="renameInput" type="text" value="${esc(p.id)}" class="input" />`,
          `<button id="rCancel" class="btn">Cancel</button><button id="rSave" class="btn btn-primary">Rename</button>`
        );
        $('rCancel').onclick = closeModal;
        $('rSave').onclick = async () => {
          const v = $('renameInput').value.trim();
          if (!v) return;
          const res = await api(`/api/projects/${encodeURIComponent(p.id)}`, {
            method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ new_name: v }),
          });
          closeModal();
          await refreshProjects();
          await selectProject(res.id);
          showToast(`Renamed to "${res.id}"`);
        };
      } else if (act === 'delete') {
        openModal(
          'Delete Project Permanently',
          `<p style="margin:0;font-size:12.5px;color:var(--muted-foreground);line-height:1.5;">This will permanently delete <strong>${esc(p.title)}</strong> and all generated audio files on disk. This cannot be undone.</p>`,
          `<button id="dCancel" class="btn">Cancel</button><button id="dConfirm" class="btn btn-danger">Delete Permanently</button>`
        );
        $('dCancel').onclick = closeModal;
        $('dConfirm').onclick = async () => {
          await api(`/api/projects/${encodeURIComponent(p.id)}`, { method: 'DELETE' });
          closeModal();
          await refreshProjects();
          await selectProject(state.projects[0]?.id || null);
          showToast(`Deleted "${p.title}"`, 'warning');
        };
      }
    } catch (e) {
      showToast(e.message, 'error');
    }
  };
});

// --- Generation Controls ---
$('startGenBtn').onclick = async () => {
  const p = state.activeProject;
  if (!p) return;
  try {
    state.job = await api('/api/generation/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project: p.id,
        voice: p.voice,
        model_type: p.model_type,
        mode: p.mode,
        num_workers: p.num_workers,
        auto_compile: p.auto_compile,
      }),
    });
    renderDock();
  } catch (e) {
    showToast(e.message, 'error');
  }
};

$('pauseNowBtn').onclick = async () => {
  const res = await api('/api/generation/pause', { method: 'POST' });
  showToast(res.message, 'warning');
};
$('pauseAfterChBtn').onclick = async () => {
  const res = await api('/api/generation/pause-after-chapter', { method: 'POST' });
  state.job.pause_after_chapter = res.pause_after_chapter;
  renderDock();
  showToast(res.pause_after_chapter ? 'Will pause after current chapter finishes' : 'Pause after chapter cancelled');
};

const toggleLogs = () => { state.logsOpen = !state.logsOpen; renderLogs(); };
$('toggleLogBtnIdle').onclick = toggleLogs;
$('toggleLogBtnActive').onclick = toggleLogs;
$('closeLogsBtn').onclick = () => { state.logsOpen = false; renderLogs(); };
$('clearLogsBtn').onclick = () => api('/api/generation/logs/clear', { method: 'POST' });

// --- Live SSE Connection ---
function connectSSE() {
  if (state.eventSource) state.eventSource.close();
  const es = new EventSource('/api/events');
  state.eventSource = es;

  es.onmessage = async (evt) => {
    if (!evt.data) return;
    const msg = JSON.parse(evt.data);
    const { type, data } = msg;

    if (type === 'job_state') {
      const wasBusy = state.job.status !== 'idle';
      state.job = data;
      renderDock();
      renderLogs();
      refreshGpuStatus();
      if (wasBusy && data.status === 'idle' && state.activeProject) {
        await refreshProjects();
        await selectProject(state.activeProject.id);
      }
    } else if (type === 'progress') {
      Object.assign(state.job, {
        current_chapter: data.chapter_title,
        current_chapter_idx: data.chapter_idx,
        current_chunk: data.current_chunk,
        total_chunks: data.total_chunks,
        job_pct: data.job_pct,
        book_pct: data.book_pct,
        eta: data.eta,
        elapsed_sec: data.elapsed_sec,
        rate_per_min: data.rate_per_min,
        stage: data.stage,
        full_cast: data.full_cast,
        active_workers: data.active_workers,
      });
      if (state.activeProject?.id === data.project) {
        const ch = state.activeProject.chapters.find(c => c.index === data.chapter_idx);
        if (ch && ch.status !== 'done') {
          ch.status = 'in_progress';
          ch.done_chunks = data.current_chunk;
          if (data.total_chunks) ch.total_chunks = data.total_chunks;
          updateChapterRowProgress(data.chapter_idx, data.current_chunk, data.total_chunks || ch.total_chunks);
        }
        state.activeProject.progress_pct = Math.round(data.book_pct);
        renderHeader();
      }
      renderDock();
    } else if (type === 'chapter_done') {
      await refreshProjects();
      if (state.activeProject?.id === data.project) {
        await selectProject(data.project);
      }
    } else if (type === 'm4b_progress') {
      Object.assign(state.job, { m4b_pct: data.pct, m4b_elapsed: data.elapsed, m4b_total: data.total });
      renderDock();
    } else if (type === 'm4b_done') {
      await refreshProjects();
      if (state.activeProject?.id === data.project) await selectProject(data.project);
      showToast(`Compiled ${data.filename}`);
    } else if (type === 'log') {
      state.job.logs = [data.line, ...(state.job.logs || [])].slice(0, 500);
      renderLogs();
    } else if (type === 'logs_cleared') {
      state.job.logs = [];
      renderLogs();
    } else if (type === 'tag_state' || type === 'tag_progress') {
      const wasRunning = state.tagJob?.status === 'running';
      state.tagJob = data;
      if (typeof window.onTagJobUpdate === 'function') window.onTagJobUpdate(data);
      if (wasRunning && data.status === 'idle' && state.activeProject) {
        await refreshProjects();
        await selectProject(state.activeProject.id);
        if (data.error) showToast(`Tagging error: ${data.error}`, 'error');
        else if (data.last_message) showToast(data.last_message);
      }
    }
  };
}

// Director & Casting UI moved to static/director.js (openDirectorDrawer).

// --- Init ---
async function boot() {
  initTheme();
  await Promise.all([refreshProjects(), refreshVoices(), refreshGpuStatus()]);
  const savedProj = localStorage.getItem('chatterbox_active_project');
  const initialId = state.projects.some(p => p.id === savedProj) ? savedProj : state.projects[0]?.id;
  if (initialId) await selectProject(initialId);
  else renderAll();

  state.job = await api('/api/generation/state');
  try { state.tagJob = await api('/api/director/auto-tag/state'); } catch (_) {}
  renderDock();
  renderLogs();
  connectSSE();
  setInterval(refreshGpuStatus, 10000);
}

boot().catch(e => showToast(`Startup error: ${e.message}`, 'error'));
