// Director, Book-Wide Casting Passport (with gender/lang auto-cast), & QA Inspector UI.
// Uses globals provided by app.js: $, esc, api, state, openDrawer, showToast, autoResizeTextarea, selectProject, fmtDuration.

let _tagElapsedTimerId = null;
let _tagElapsedAnchorMs = null;

function _stopTagElapsedTimer() {
  if (_tagElapsedTimerId) {
    clearInterval(_tagElapsedTimerId);
    _tagElapsedTimerId = null;
  }
  _tagElapsedAnchorMs = null;
}

function _formatTagTelemetry(tj, elapsedOverride) {
  const sec = elapsedOverride != null ? elapsedOverride : (tj.elapsed_sec || 0);
  const elStr = (typeof fmtDuration === 'function' ? fmtDuration(sec) : null) || '00:00';
  const spw = tj.sec_per_win > 0 ? ` · ${tj.sec_per_win} s/win` : '';
  return `Elapsed ${elStr} · ETA ${tj.eta || 'Estimating...'}${spw} · ${tj.model || ''}`;
}

function _syncTagElapsedTimer(tj) {
  const el = $('dirTagTelemetry');
  if (!el || !tj || tj.status !== 'running') {
    _stopTagElapsedTimer();
    return;
  }
  if (tj.elapsed_sec != null && Number.isFinite(tj.elapsed_sec)) {
    _tagElapsedAnchorMs = Date.now() - tj.elapsed_sec * 1000;
  } else if (_tagElapsedAnchorMs == null) {
    _tagElapsedAnchorMs = Date.now();
  }
  if (!_tagElapsedTimerId) {
    _tagElapsedTimerId = setInterval(() => {
      const target = $('dirTagTelemetry');
      if (!target || !state.tagJob || state.tagJob.status !== 'running') {
        _stopTagElapsedTimer();
        return;
      }
      const sec = _tagElapsedAnchorMs != null ? (Date.now() - _tagElapsedAnchorMs) / 1000 : (state.tagJob.elapsed_sec || 0);
      target.textContent = _formatTagTelemetry(state.tagJob, sec);
    }, 1000);
  }
}

function _renderTagJobPanel(tj) {
  const wrap = $('dirTagProgressBox');
  const oneBtn = $('dirAutoTagBtn');
  const batchBtn = $('dirAutoTagSelectedBtn');
  const stopBtn = $('dirAutoTagStopBtn');
  if (!wrap) {
    _stopTagElapsedTimer();
    return;
  }
  const running = tj && tj.status === 'running';
  if (oneBtn) oneBtn.disabled = !!running;
  if (batchBtn) {
    const hasSel = (state.activeProject?.chapters || []).some(c => c.selected);
    batchBtn.disabled = !!running || !hasSel;
  }
  if (stopBtn) {
    stopBtn.classList.toggle('hidden', !running);
    if (!running) stopBtn.disabled = false;
  }

  if (!running && !(tj && tj.last_message)) {
    wrap.classList.add('hidden');
    _stopTagElapsedTimer();
    return;
  }
  wrap.classList.remove('hidden');
  const pct = Math.max(0, Math.min(100, Number(tj.pct || 0)));
  const titleEl = $('dirTagStageTitle');
  const winBadge = $('dirTagWinBadge');
  const bar = $('dirTagPctBar');
  const pctTxt = $('dirTagPctText');
  const tel = $('dirTagTelemetry');
  if (titleEl) titleEl.textContent = tj.last_message || (running ? 'Tagging…' : 'Idle');
  if (winBadge) winBadge.textContent = `${tj.done_windows || 0} / ${tj.total_windows || 0} win`;
  if (bar) bar.style.width = `${pct}%`;
  if (pctTxt) pctTxt.textContent = `${Math.round(pct)}%`;
  if (tel) {
    if (running) {
      _syncTagElapsedTimer(tj);
      const sec = _tagElapsedAnchorMs != null ? (Date.now() - _tagElapsedAnchorMs) / 1000 : (tj.elapsed_sec || 0);
      tel.textContent = _formatTagTelemetry(tj, sec);
    } else {
      _stopTagElapsedTimer();
      tel.textContent = tj.error
        ? `Error: ${tj.error}`
        : `Completed in ${(typeof fmtDuration === 'function' ? fmtDuration(tj.elapsed_sec) : null) || '00:00'} · ${tj.tagged_dialogues || 0} dialogues`;
    }
  }
}

window.onTagJobUpdate = (tj) => {
  _renderTagJobPanel(tj);
};

function buildGroupedVoiceOptions(availableVoices, selectedValue, emptyLabel, presetsMeta, excludedSet) {
  const groups = { 'Female (EN)': [], 'Male (EN)': [], 'Russian / Other': [] };
  const meta = presetsMeta || {};
  for (const v of (availableVoices || [])) {
    if (v === 'Default Voice') continue;
    if (excludedSet && excludedSet.has(v) && v !== selectedValue) continue;
    const info = meta[v] || {};
    const lang = (info.lang || 'en').toLowerCase();
    const g = (info.gender || 'unknown').toLowerCase();
    if (lang !== 'en') {
      groups['Russian / Other'].push(v);
    } else if (g === 'female') {
      groups['Female (EN)'].push(v);
    } else if (g === 'male') {
      groups['Male (EN)'].push(v);
    } else {
      groups['Russian / Other'].push(v);
    }
  }
  let html = `<option value="">${esc(emptyLabel)}</option>`;
  for (const [grp, items] of Object.entries(groups)) {
    if (!items.length) continue;
    html += `<optgroup label="${esc(grp)}">`;
    for (const v of items) {
      const label = v.includes('/') ? v.slice(v.indexOf('/') + 1) : v;
      const excl = excludedSet && excludedSet.has(v) ? ' (excluded)' : '';
      html += `<option value="${esc(v)}" title="${esc(v)}" ${v === selectedValue ? 'selected' : ''}>${esc(label + excl)}</option>`;
    }
    html += `</optgroup>`;
  }
  return html;
}

function _shortPresetLabel(name) {
  const base = name.includes('/') ? name.slice(name.indexOf('/') + 1) : name;
  return base.replace(/\.(mp3|wav)$/i, '');
}

async function openDirectorDrawer(opts = {}) {
  const proj = state.activeProject;
  if (!proj) {
    showToast('Select a project first.', 'warning');
    return;
  }
  const projectId = proj.id;
  const bookTitle = proj.title || proj.id;

  let casting = {
    characters: {},
    voice_map: {},
    excluded_voices: [],
    available_voices: [],
    presets_meta: {},
    passport: [],
    has_book_passport: false,
    summary: { total_chapters: 0, total_segments: 0 },
  };
  try {
    casting = await api(`/api/casting/${encodeURIComponent(projectId)}/passport`);
  } catch (e) {
    showToast(`Could not load casting passport: ${e.message}`, 'warning');
  }

  const chapters = proj.chapters || [];
  const defaultRealIdx = chapters.findIndex(c => (c.word_count || 0) >= 500);
  const initialChapterIdx = Number.isInteger(opts.chapterIdx) && opts.chapterIdx >= 0 && opts.chapterIdx < chapters.length
    ? opts.chapterIdx
    : (defaultRealIdx >= 0 ? defaultRealIdx : 0);
  const hasPassport = Boolean(
    casting.has_book_passport
    || (casting.passport && casting.passport.length)
    || Object.keys(casting.characters || {}).length
  );
  let activeTab = opts.tab || (hasPassport ? 'casting' : 'script');
  let passportSearch = '';
  let passportFilter = 'all'; // 'all' | 'tier1' | 'female' | 'male'
  let passportShowAll = false;
  let dirty = false;
  let localExcluded = Array.from(new Set(casting.excluded_voices || []));
  let localVoiceMap = { ...(casting.voice_map || {}) };
  let promptDraft = '';
  let jsonDraft = '';
  let selectedChapterIdx = initialChapterIdx;
  let lastQaData = null;
  let localModels = ['qwen2.5:14b', 'gemma4:26b'];
  let selectedLocalModel = localStorage.getItem('chatterbox_llm_model') || 'qwen2.5:14b';

  try {
    const mRes = await api('/api/director/models');
    if (Array.isArray(mRes.models) && mRes.models.length) {
      localModels = mRes.models;
      if (!localModels.includes(selectedLocalModel)) {
        selectedLocalModel = mRes.default || localModels[0];
      }
    }
  } catch (_) {}

  const chapterOpts = (selIdx) => chapters.map((c, idx) => {
    const qaTag = c.qa_has_report
      ? (c.qa_needs_review > 0 ? ` [⚠ ${c.qa_needs_review} QA]` : ' [✓ QA]')
      : '';
    const tb = String(c.tagged_by || '');
    const srcTag = tb.startsWith('llm:')
      ? ` [✓ LLM${c.script_coverage_pct != null ? ' ' + Math.round(c.script_coverage_pct) + '%' : ''}]`
      : (tb === 'no_dialogue' ? ' [narration]' : (c.has_script ? ' [regex]' : ''));
    return `<option value="${idx}" ${idx === selIdx ? 'selected' : ''}>${esc((c.title || `Chapter ${idx + 1}`) + srcTag + qaTag)}</option>`;
  }).join('');

  const summaryBadge = casting.has_book_passport
    ? `${casting.summary.total_chapters} ch · ${casting.summary.total_segments.toLocaleString()} seg`
    : 'chapter mode';

  const setDirty = (val) => {
    dirty = val;
    const btn = $('dirSaveCastingBtn');
    if (btn) {
      btn.textContent = dirty ? 'Save Casting Map •' : 'Save Casting Map';
    }
  };

  const renderTabsHtml = () => `
    <div class="setup-tabs">
      <button type="button" data-dir-tab="casting" class="setup-tab ${activeTab === 'casting' ? 'active' : ''}">Casting Passport</button>
      <button type="button" data-dir-tab="script" class="setup-tab ${activeTab === 'script' ? 'active' : ''}">Script Director</button>
      <button type="button" data-dir-tab="qa" class="setup-tab ${activeTab === 'qa' ? 'active' : ''}">QA Inspector</button>
    </div>
  `;

  const renderBodyShell = () => {
    const bodyHtml = `
      ${renderTabsHtml()}
      <div id="dirTabContent" class="dir-stack"></div>
    `;
    const footerHtml = activeTab === 'casting'
      ? `<button id="dirCloseBtn" class="btn">Close</button><button id="dirSaveCastingBtn" class="btn btn-primary">${dirty ? 'Save Casting Map •' : 'Save Casting Map'}</button>`
      : `<button id="dirCloseBtn" class="btn">Close</button>`;
    openDrawer('Director & Casting', `${bookTitle} · ${summaryBadge}`, bodyHtml, footerHtml, { wide: true });

    $('dirCloseBtn').onclick = () => {
      if (dirty && !window.confirm('You have unsaved casting changes. Close anyway?')) return;
      closeDrawer();
    };
    document.querySelectorAll('[data-dir-tab]').forEach(btn => {
      btn.onclick = () => {
        activeTab = btn.dataset.dirTab;
        renderBodyShell();
        if (activeTab === 'qa') loadQaForChapter(selectedChapterIdx);
      };
    });

    if (activeTab === 'casting') renderCastingTab();
    else if (activeTab === 'script') renderScriptTab();
    else renderQaTab();
  };

  const getAllEntries = () => {
    if (casting.passport && casting.passport.length) return casting.passport;
    return Object.entries(casting.characters || {}).map(([spk, info]) => ({
      speaker: spk,
      gender: info.gender || 'unknown',
      note: info.note || '',
      share_pct: null,
      tier: spk === 'narrator' ? 'tier1_narrator' : 'tier1_main',
    }));
  };

  const renderExcludedChips = () => {
    const chipBox = $('dirExcludedChips');
    if (!chipBox) return;
    if (!localExcluded.length) {
      chipBox.innerHTML = `<span class="dir-hint">No voices excluded for this book.</span>`;
      return;
    }
    chipBox.innerHTML = localExcluded.map(v => `
      <span class="chip" title="${esc(v)}">
        <span>${esc(_shortPresetLabel(v))}</span>
        <button type="button" class="chip-remove" data-remove-excl="${esc(v)}" title="Remove exclusion">×</button>
      </span>
    `).join('');
    chipBox.querySelectorAll('[data-remove-excl]').forEach(btn => {
      btn.onclick = () => {
        const target = btn.dataset.removeExcl;
        localExcluded = localExcluded.filter(x => x !== target);
        setDirty(true);
        renderExcludedChips();
        renderExcludeAdder();
        renderPassportRows();
      };
    });
  };

  const renderExcludeAdder = () => {
    const sel = $('dirExcludeSelect');
    if (!sel) return;
    const exclSet = new Set(localExcluded);
    const candidates = (casting.available_voices || []).filter(v => v !== 'Default Voice' && !exclSet.has(v));
    sel.innerHTML = `<option value="">+ Exclude voice for this book…</option>` +
      candidates.map(v => `<option value="${esc(v)}">${esc(_shortPresetLabel(v))}</option>`).join('');
  };

  const renderPassportRows = () => {
    const box = $('dirPassportBox');
    if (!box) return;
    const exclSet = new Set(localExcluded);
    const allEntries = getAllEntries();

    if (!allEntries.length) {
      box.innerHTML = `<div class="dir-hint">No characters yet. Switch to <strong>Script Director</strong> to import a chapter script.</div>`;
      return;
    }

    const q = passportSearch.trim().toLowerCase();
    const filtered = allEntries.filter(e => {
      if (passportFilter === 'tier1') {
        const isT1 = e.tier === 'tier1_narrator' || e.tier === 'tier1_main' || e.tier === 'tier1_special' || (e.share_pct != null && e.share_pct >= 0.7);
        if (!isT1) return false;
      } else if (passportFilter === 'female' && e.gender !== 'female') {
        return false;
      } else if (passportFilter === 'male' && e.gender !== 'male') {
        return false;
      }
      if (q && !String(e.speaker || '').toLowerCase().includes(q) && !String(e.note || '').toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    const limit = passportShowAll || q ? filtered.length : 30;
    const visible = filtered.slice(0, limit);

    const tierBadge = (t, share) => {
      if (t === 'tier1_narrator') return '<span class="pill pill-primary">Narrator</span>';
      if (t === 'tier1_main' || t === 'tier1_special' || (share != null && share >= 0.7)) {
        return '<span class="pill pill-success">Tier 1</span>';
      }
      if (t === 'tier2_generic') return '<span class="pill pill-muted">Tier 2</span>';
      return '<span class="pill pill-muted">Pool</span>';
    };

    const genRow = (key, label) => {
      const cur = localVoiceMap[key] || '';
      const opts = buildGroupedVoiceOptions(casting.available_voices, cur, '(none → Narrator)', casting.presets_meta, exclSet);
      return `
        <div class="dir-passport-row is-pool">
          <div class="dir-speaker-info">
            <div class="dir-speaker-title"><strong>${esc(label)}</strong> <span class="pill pill-muted">Pool</span></div>
          </div>
          <select class="select dir-voice-select" data-speaker="${esc(key)}" title="${esc(cur || '(none → Narrator)')}">${opts}</select>
          <button type="button" class="btn btn-sm dir-preview-btn" data-speaker="${esc(key)}" title="Play last test (or generate if missing)">▶</button>
        </div>`;
    };

    const rowsHtml = visible.map(e => {
      const cur = localVoiceMap[e.speaker] || '';
      const opts = buildGroupedVoiceOptions(casting.available_voices, cur, '(auto fallback)', casting.presets_meta, exclSet);
      const share = e.share_pct != null ? ` · <span class="font-mono">${e.share_pct}%</span>` : '';
      const gTag = e.gender === 'female' ? 'F' : (e.gender === 'male' ? 'M' : '?');
      const cInfo = (casting.characters || {})[e.speaker] || {};
      const ageVal = e.age || cInfo.age || '';
      const noteRaw = e.note || cInfo.note || '';
      const agePill = ageVal && ageVal !== 'unknown' ? ` · ${esc(ageVal)}` : '';
      const noteText = `${e.lines != null ? e.lines + ' lines' : ''}${noteRaw ? (e.lines != null ? ' — ' : '') + noteRaw : ''}`;
      return `
        <div class="dir-passport-row">
          <div class="dir-speaker-info">
            <div class="dir-speaker-title">
              <strong>${esc(e.speaker)}</strong>
              <span class="pill pill-muted">${gTag}${agePill}</span>
              ${tierBadge(e.tier, e.share_pct)}${share}
            </div>
            ${noteText ? `<div class="dir-speaker-note" title="${esc(noteText)}">${esc(noteText)}</div>` : ''}
          </div>
          <select class="select dir-voice-select" data-speaker="${esc(e.speaker)}" title="${esc(cur || '(auto fallback)')}">${opts}</select>
          <button type="button" class="btn btn-sm dir-preview-btn" data-speaker="${esc(e.speaker)}" title="Play last test (or generate if missing)">▶</button>
        </div>`;
    }).join('');

    const moreBtn = filtered.length > visible.length
      ? `<button type="button" id="dirShowAllBtn" class="btn" style="margin-top:8px;width:100%;">Show all ${filtered.length} characters</button>`
      : '';

    box.innerHTML = (!q && passportFilter === 'all'
      ? genRow('__generic_male__', 'Generic Male') + genRow('__generic_female__', 'Generic Female')
      : '') + (rowsHtml || `<div class="dir-hint" style="padding:12px 0;">No characters match the current filter.</div>`) + moreBtn;

    box.querySelectorAll('.dir-voice-select').forEach(sel => {
      sel.onchange = () => {
        const spk = sel.dataset.speaker;
        if (sel.value) localVoiceMap[spk] = sel.value;
        else delete localVoiceMap[spk];
        sel.title = sel.value || '(auto fallback)';
        setDirty(true);
      };
    });

    const showAllBtn = $('dirShowAllBtn');
    if (showAllBtn) {
      showAllBtn.onclick = () => {
        passportShowAll = true;
        renderPassportRows();
      };
    }

    box.querySelectorAll('.dir-preview-btn').forEach(btn => {
      btn.onclick = async () => {
        const spk = btn.dataset.speaker;
        const presetName = localVoiceMap[spk] || '';
        if (!presetName) {
          showToast('Choose a voice preset first.', 'warning');
          return;
        }
        const mType = proj.model_type || 'original';
        btn.disabled = true;
        btn.textContent = '…';
        try {
          const res = await api('/api/voices/test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ preset_name: presetName, model_type: mType, force: false }),
          });
          $('dirPreviewBox').classList.remove('hidden');
          $('dirPreviewLabel').textContent = `${spk} → ${_shortPresetLabel(presetName)} (${res.cached ? 'cached' : 'fresh'})`;
          const audio = $('dirPreviewAudio');
          audio.src = res.audio_url;
          audio.play().catch(() => {});
        } catch (e) {
          showToast(`Preview failed: ${e.message}`, 'error');
        } finally {
          btn.disabled = false;
          btn.textContent = '▶';
        }
      };
    });
  };

  const renderCastingTab = () => {
    const content = $('dirTabContent');
    content.innerHTML = `
      <div id="dirPreviewBox" class="sticky-preview hidden">
        <div class="sticky-preview-head">
          <span id="dirPreviewLabel"></span>
          <button type="button" id="dirPreviewClose" class="btn btn-ghost btn-icon-sm" title="Hide preview">×</button>
        </div>
        <audio id="dirPreviewAudio" controls></audio>
      </div>

      <div class="dir-section">
        <div class="dir-label-row">
          <span class="dir-label">Excluded voices (this book only)</span>
          <button type="button" id="dirAutoCastBtn" class="btn btn-sm" title="Fill empty roles by gender, age, F0 &amp; book description">Smart Auto-Cast</button>
        </div>
        <div id="dirExcludedChips" class="chip-list"></div>
        <div class="dir-row">
          <select id="dirExcludeSelect" class="select input-sm"></select>
        </div>
      </div>

      <div class="dir-section" style="border-top:1px solid var(--border);padding-top:12px;">
        <div class="dir-label-row">
          <span class="dir-label">Casting Passport (80/20)</span>
          <span id="dirSegSummary" class="pill pill-muted font-mono">${esc(summaryBadge)}</span>
        </div>
        <div class="dir-passport-filters">
          <div class="search-wrap">
            <svg class="search-icon" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z"/></svg>
            <input id="dirPassportSearch" type="text" class="input input-sm search-input" placeholder="Search character…" value="${esc(passportSearch)}" />
          </div>
          <div class="filter-pills">
            <button type="button" data-pf="all" class="filter-pill ${passportFilter === 'all' ? 'active' : ''}">All</button>
            <button type="button" data-pf="tier1" class="filter-pill ${passportFilter === 'tier1' ? 'active' : ''}">Tier 1</button>
            <button type="button" data-pf="female" class="filter-pill ${passportFilter === 'female' ? 'active' : ''}">F</button>
            <button type="button" data-pf="male" class="filter-pill ${passportFilter === 'male' ? 'active' : ''}">M</button>
          </div>
        </div>
        <div id="dirPassportBox"></div>
      </div>
    `;

    $('dirPreviewClose').onclick = () => {
      $('dirPreviewAudio').pause();
      $('dirPreviewBox').classList.add('hidden');
    };
    $('dirExcludeSelect').onchange = (e) => {
      const val = e.target.value;
      if (!val) return;
      if (!localExcluded.includes(val)) {
        localExcluded.push(val);
        setDirty(true);
      }
      renderExcludedChips();
      renderExcludeAdder();
      renderPassportRows();
    };
    $('dirPassportSearch').oninput = (e) => {
      passportSearch = e.target.value;
      renderPassportRows();
    };
    content.querySelectorAll('[data-pf]').forEach(btn => {
      btn.onclick = () => {
        passportFilter = btn.dataset.pf;
        content.querySelectorAll('[data-pf]').forEach(b => b.classList.toggle('active', b === btn));
        renderPassportRows();
      };
    });
    $('dirAutoCastBtn').onclick = async () => {
      try {
        const res = await api(`/api/casting/${encodeURIComponent(projectId)}/auto`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ book_lang: 'en', excluded_voices: localExcluded }),
        });
        localVoiceMap = { ...(res.voice_map || {}) };
        localExcluded = Array.from(new Set(res.excluded_voices || localExcluded));
        setDirty(false);
        renderExcludedChips();
        renderExcludeAdder();
        renderPassportRows();
        showToast('Auto-cast filled missing roles!');
      } catch (e) {
        showToast(`Auto-cast error: ${e.message}`, 'error');
      }
    };
    $('dirSaveCastingBtn').onclick = async () => {
      try {
        await api(`/api/casting/${encodeURIComponent(projectId)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ voice_map: localVoiceMap, excluded_voices: localExcluded }),
        });
        casting.voice_map = { ...localVoiceMap };
        casting.excluded_voices = [...localExcluded];
        setDirty(false);
        showToast('Casting map & exclusions saved!');
      } catch (e) {
        showToast(`Save error: ${e.message}`, 'error');
      }
    };

    renderExcludedChips();
    renderExcludeAdder();
    renderPassportRows();
  };

  const updatePromptStats = () => {
    const el = $('dirPromptStats');
    if (!el) return;
    const len = ($('dirPromptBox')?.value || '').length;
    el.textContent = len ? `${len.toLocaleString()} chars · ~${Math.round(len / 4).toLocaleString()} tok` : '';
  };

  let scriptMode = localStorage.getItem('chatterbox_script_mode') || 'external'; // 'local' | 'external'
  let extBatchSize = 800;
  let extSkipTagged = true;
  let extFollowUp = false;
  let extBatchIdx = 0;
  let extBatchesData = { total_chapters: chapters.length, tagged_chapters: 0, batches: [] };

  const renderScriptTab = () => {
    const content = $('dirTabContent');
    const modeBar = `
      <div class="filter-pills" style="width:100%;display:flex;">
        <button type="button" data-smode="local" class="filter-pill ${scriptMode === 'local' ? 'active' : ''}" style="flex:1;">Local LLM (Ollama)</button>
        <button type="button" data-smode="external" class="filter-pill ${scriptMode === 'external' ? 'active' : ''}" style="flex:1;">External Chat (Gemini / Claude)</button>
      </div>
    `;

    if (scriptMode === 'local') {
      const modelOpts = localModels.map(m =>
        `<option value="${esc(m)}" ${m === selectedLocalModel ? 'selected' : ''}>${esc(m)}</option>`
      ).join('');
      const selectedChaps = (proj.chapters || []).filter(c => c.selected);
      content.innerHTML = `
        ${modeBar}
        <div class="dir-hint" style="font-size:11.5px;">Runs automatically on your GPU via Ollama. Preserves 100% of prose and tags only speaker + emotion.</div>
        <div class="dir-section">
          <label class="dir-label">Chapter</label>
          <select id="dirChapterSelect" class="select">${chapterOpts(selectedChapterIdx)}</select>
        </div>
        <div class="ext-step-card">
          <div class="dir-label-row">
            <label class="dir-label" for="dirLocalModelSelect">Local Ollama Model</label>
            <span class="pill pill-success" style="font-size:10px;">100% lossless</span>
          </div>
          <select id="dirLocalModelSelect" class="select font-mono" style="font-size:11.5px;">${modelOpts}</select>
          <div id="dirEstimateBox" class="dir-hint font-mono" style="font-size:11px;line-height:1.5;">Calculating estimate…</div>
          <div class="dir-row" style="margin-top:2px;">
            <button type="button" id="dirAutoTagBtn" class="btn btn-primary" style="flex:1;">Tag This Chapter</button>
            <button type="button" id="dirAutoTagSelectedBtn" class="btn" style="flex:1;" ${selectedChaps.length ? '' : 'disabled'}>Tag Checked (${selectedChaps.length})</button>
            <button type="button" id="dirAutoTagStopBtn" class="btn btn-danger-soft hidden">Stop</button>
          </div>
          <div id="dirTagProgressBox" class="hidden" style="display:flex;flex-direction:column;gap:6px;padding-top:8px;border-top:1px dashed var(--border);">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;">
              <strong id="dirTagStageTitle" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;">Preparing…</strong>
              <span id="dirTagWinBadge" class="pill pill-primary font-mono tabular-nums" style="flex-shrink:0;">0 / 0 win</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
              <div class="track" style="flex:1;"><div id="dirTagPctBar" class="fill fill-primary" style="width:0%"></div></div>
              <span id="dirTagPctText" class="font-mono tabular-nums" style="font-size:11px;width:34px;text-align:right;">0%</span>
            </div>
            <div id="dirTagTelemetry" class="font-mono tabular-nums" style="font-size:11px;color:var(--muted-foreground);">Estimating…</div>
          </div>
        </div>
      `;

      content.querySelectorAll('[data-smode]').forEach(b => {
        b.onclick = () => {
          scriptMode = b.dataset.smode;
          localStorage.setItem('chatterbox_script_mode', scriptMode);
          renderScriptTab();
        };
      });

      const refreshEstimates = async () => {
        const box = $('dirEstimateBox');
        if (!box) return;
        const model = $('dirLocalModelSelect')?.value || selectedLocalModel;
        const checkedIndices = (proj.chapters || []).filter(c => c.selected).map(c => c.index);
        try {
          const [oneEst, allEst] = await Promise.all([
            api('/api/director/estimate', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ book_title: projectId, chapter_indices: [selectedChapterIdx], model }),
            }),
            checkedIndices.length
              ? api('/api/director/estimate', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ book_title: projectId, chapter_indices: checkedIndices, model }),
                })
              : Promise.resolve(null),
          ]);
          const calTag = oneEst.calibrated ? '' : ' (est.)';
          const line1 = `This chapter: ${oneEst.windows} win · ${oneEst.dialogues} dlg · Est. ${oneEst.est_label}${calTag}`;
          const line2 = allEst
            ? `<br/>Checked (${allEst.chapters}): ${allEst.windows} win · ${allEst.dialogues.toLocaleString()} dlg · Est. ${allEst.est_label}`
            : '';
          box.innerHTML = line1 + line2;
        } catch (e) {
          box.textContent = `Estimate unavailable: ${e.message}`;
        }
      };

      const startTaggingRun = async (indices) => {
        if (!indices.length) {
          showToast('No chapters selected.', 'warning');
          return;
        }
        const model = $('dirLocalModelSelect').value || selectedLocalModel;
        try {
          const st = await api('/api/director/auto-tag/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ book_title: projectId, chapter_indices: indices, model }),
          });
          state.tagJob = st;
          _renderTagJobPanel(st);
        } catch (e) {
          showToast(`Auto-tag error: ${e.message}`, 'error');
        }
      };

      $('dirLocalModelSelect').onchange = (e) => {
        selectedLocalModel = e.target.value;
        localStorage.setItem('chatterbox_llm_model', selectedLocalModel);
        refreshEstimates();
      };
      $('dirChapterSelect').onchange = (e) => {
        selectedChapterIdx = parseInt(e.target.value, 10) || 0;
        refreshEstimates();
      };
      $('dirAutoTagBtn').onclick = () => startTaggingRun([selectedChapterIdx]);
      $('dirAutoTagSelectedBtn').onclick = () => {
        const indices = (proj.chapters || []).filter(c => c.selected).map(c => c.index);
        startTaggingRun(indices);
      };
      $('dirAutoTagStopBtn').onclick = async () => {
        $('dirAutoTagStopBtn').disabled = true;
        try {
          const st = await api('/api/director/auto-tag/stop', { method: 'POST' });
          state.tagJob = st;
          _renderTagJobPanel(st);
        } catch (e) {
          showToast(e.message, 'error');
        }
      };
      _renderTagJobPanel(state.tagJob);
      refreshEstimates();
      return;
    }

    // --- External Chat (Gemini / ChatGPT / Claude) guided 3-step batch workflow ---
    content.innerHTML = `
      ${modeBar}
      <div class="ext-step-card" style="padding:9px 12px;">
        <div class="dir-label-row">
          <span class="dir-label" id="extProgLabel">LLM Tagged: …</span>
          <label style="display:flex;align-items:center;gap:6px;font-size:11.5px;cursor:pointer;color:var(--muted-foreground);">
            <input id="extSkipTaggedChk" type="checkbox" class="checkbox" ${extSkipTagged ? 'checked' : ''} />
            <span>Skip already tagged</span>
          </label>
        </div>
        <div class="track"><div id="extProgBar" class="fill fill-success" style="width:0%"></div></div>
      </div>

      <div class="ext-step-card">
        <div class="ext-step-head">
          <span class="ext-step-title"><span class="ext-step-badge">1</span>Choose Batch Size</span>
          <label style="display:flex;align-items:center;gap:6px;font-size:11px;cursor:pointer;color:var(--muted-foreground);" title="Send shorter 3-line header when continuing in the same LLM chat">
            <input id="extFollowUpChk" type="checkbox" class="checkbox" ${extFollowUp ? 'checked' : ''} />
            <span>Follow-up chat</span>
          </label>
        </div>
        <div class="dir-row">
          <select id="extBatchSizeSelect" class="select input-sm">
            <option value="800" ${extBatchSize === 800 ? 'selected' : ''}>~800 dialogues (~5 ch · Recommended)</option>
            <option value="400" ${extBatchSize === 400 ? 'selected' : ''}>~400 dialogues (~2–3 ch · Safer)</option>
            <option value="1" ${extBatchSize === 1 ? 'selected' : ''}>1 chapter at a time</option>
            <option value="0" ${extBatchSize === 0 ? 'selected' : ''}>All remaining (for file download)</option>
          </select>
        </div>
        <div class="ext-batch-nav">
          <button type="button" id="extPrevBatchBtn" class="btn btn-ghost btn-icon-sm">‹</button>
          <span id="extBatchSummary" class="font-mono" style="text-align:center;flex:1;">Loading batches…</span>
          <button type="button" id="extNextBatchBtn" class="btn btn-ghost btn-icon-sm">›</button>
        </div>
      </div>

      <div class="ext-step-card">
        <div class="ext-step-head">
          <span class="ext-step-title"><span class="ext-step-badge">2</span>Send Prompt to LLM</span>
        </div>
        <div class="dir-hint" style="font-size:11.5px;">Copy this compact batch and paste it into Gemini, ChatGPT, or Claude. Wait for the JSON reply.</div>
        <div class="dir-row">
          <button type="button" id="extCopyBatchBtn" class="btn btn-primary" style="flex:1;">Copy Batch</button>
          <button type="button" id="extDownloadBtn" class="btn" title="Download batch as a .txt file for file upload">Download .txt</button>
        </div>
      </div>

      <div class="ext-step-card">
        <div class="ext-step-head">
          <span class="ext-step-title"><span class="ext-step-badge">3</span>Import JSON Response</span>
          <button type="button" id="extPasteImportBtn" class="btn btn-sm btn-primary" title="Read JSON straight from clipboard and import">Paste &amp; Import</button>
        </div>
        <div id="extDropzone" class="dropzone" style="padding:10px;font-size:11.5px;color:var(--muted-foreground);">
          Drop a <code>.json</code> / <code>.txt</code> reply here, or paste below
          <input id="extFileInput" type="file" accept=".json,.txt,.md" class="hidden" />
        </div>
        <textarea id="dirJsonBox" class="textarea textarea-autogrow font-mono" style="font-size:11px;" placeholder="Paste the LLM JSON response (supports compact multi-chapter, single-chapter, or full script JSON)…">${esc(jsonDraft)}</textarea>
        <button type="button" id="dirImportBtn" class="btn" style="width:100%;">Import &amp; Advance to Next Batch</button>
        <div id="extImportReport" class="dir-hint hidden" style="font-size:11.5px;line-height:1.45;"></div>
      </div>
    `;

    content.querySelectorAll('[data-smode]').forEach(b => {
      b.onclick = () => {
        scriptMode = b.dataset.smode;
        localStorage.setItem('chatterbox_script_mode', scriptMode);
        renderScriptTab();
      };
    });

    const jsonBox = $('dirJsonBox');
    const syncJson = () => {
      jsonDraft = jsonBox.value;
      autoResizeTextarea(jsonBox, { minHeight: 84, maxHeight: 280 });
    };
    jsonBox.oninput = syncJson;
    requestAnimationFrame(syncJson);

    const renderBatchNav = () => {
      const total = extBatchesData.total_chapters || 0;
      const tagged = extBatchesData.tagged_chapters || 0;
      const pct = total ? Math.round((tagged / total) * 100) : 0;
      if ($('extProgLabel')) $('extProgLabel').textContent = `LLM Tagged: ${tagged} / ${total} chapters (${pct}%)`;
      if ($('extProgBar')) $('extProgBar').style.width = `${pct}%`;

      const batches = extBatchesData.batches || [];
      if (!batches.length) {
        if ($('extBatchSummary')) $('extBatchSummary').textContent = 'All chapters tagged! 🎉';
        if ($('extCopyBatchBtn')) $('extCopyBatchBtn').disabled = true;
        if ($('extDownloadBtn')) $('extDownloadBtn').disabled = true;
        return;
      }
      if (extBatchIdx >= batches.length) extBatchIdx = 0;
      const b = batches[extBatchIdx];
      const firstC = b.chapter_indices[0];
      const lastC = b.chapter_indices[b.chapter_indices.length - 1];
      const rangeLbl = firstC === lastC ? `Ch ${firstC}` : `Ch ${firstC}–${lastC}`;
      if ($('extBatchSummary')) {
        $('extBatchSummary').textContent = `Batch ${extBatchIdx + 1}/${batches.length} · ${rangeLbl} (${b.dialogues} dlg · ~${Math.round(b.est_in_tokens / 1000)}k in / ~${Math.round(b.est_out_tokens / 1000)}k out)`;
      }
      if ($('extCopyBatchBtn')) $('extCopyBatchBtn').disabled = false;
      if ($('extDownloadBtn')) $('extDownloadBtn').disabled = false;
    };

    const loadBatches = async () => {
      try {
        const res = await api('/api/director/external/batches', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            book_title: projectId,
            target_dialogues: extBatchSize,
            only_untagged: extSkipTagged,
          }),
        });
        extBatchesData = res;
        renderBatchNav();
      } catch (e) {
        if ($('extBatchSummary')) $('extBatchSummary').textContent = `Error: ${e.message}`;
      }
    };

    $('extSkipTaggedChk').onchange = (e) => {
      extSkipTagged = e.target.checked;
      extBatchIdx = 0;
      loadBatches();
    };
    $('extFollowUpChk').onchange = (e) => {
      extFollowUp = e.target.checked;
    };
    $('extBatchSizeSelect').onchange = (e) => {
      extBatchSize = parseInt(e.target.value, 10);
      extBatchIdx = 0;
      loadBatches();
    };
    $('extPrevBatchBtn').onclick = () => {
      const len = (extBatchesData.batches || []).length;
      if (!len) return;
      extBatchIdx = (extBatchIdx - 1 + len) % len;
      renderBatchNav();
    };
    $('extNextBatchBtn').onclick = () => {
      const len = (extBatchesData.batches || []).length;
      if (!len) return;
      extBatchIdx = (extBatchIdx + 1) % len;
      renderBatchNav();
    };

    const fetchCurrentPrompt = async () => {
      const b = (extBatchesData.batches || [])[extBatchIdx];
      if (!b) return null;
      return api('/api/director/external/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          book_title: projectId,
          chapter_indices: b.chapter_indices,
          follow_up: extFollowUp,
        }),
      });
    };

    $('extCopyBatchBtn').onclick = async () => {
      const btn = $('extCopyBatchBtn');
      btn.disabled = true;
      btn.textContent = 'Building…';
      try {
        const res = await fetchCurrentPrompt();
        if (!res) return;
        await navigator.clipboard.writeText(res.prompt);
        showToast(`Copied ${res.chapters} chapter(s) (~${Math.round(res.est_tokens / 1000)}k tok) to clipboard!`);
        if (!extFollowUp && (extBatchesData.batches || []).length > 1) {
          extFollowUp = true;
          if ($('extFollowUpChk')) $('extFollowUpChk').checked = true;
        }
      } catch (e) {
        showToast(`Copy error: ${e.message}`, 'error');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Copy Batch';
      }
    };

    $('extDownloadBtn').onclick = async () => {
      try {
        const res = await fetchCurrentPrompt();
        if (!res) return;
        const b = extBatchesData.batches[extBatchIdx];
        const blob = new Blob([res.prompt], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `tag_batch_ch${b.chapter_indices[0]}-ch${b.chapter_indices[b.chapter_indices.length - 1]}.txt`;
        a.click();
        URL.revokeObjectURL(url);
        showToast('Downloaded batch .txt file');
      } catch (e) {
        showToast(e.message, 'error');
      }
    };

    const runImport = async (rawText) => {
      const raw = (rawText || '').trim();
      if (!raw) {
        showToast('Paste the LLM JSON response first.', 'warning');
        return;
      }
      const b = (extBatchesData.batches || [])[extBatchIdx];
      const fallbackIdx = b?.chapter_indices?.length === 1 ? b.chapter_indices[0] : selectedChapterIdx;
      const rep = $('extImportReport');
      try {
        const res = await api('/api/director/external/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            book_title: projectId,
            raw_llm_output: raw,
            fallback_chapter_idx: fallbackIdx,
          }),
        });
        casting.characters = res.characters || casting.characters;
        casting.available_voices = res.available_voices || casting.available_voices;
        casting.presets_meta = res.presets_meta || casting.presets_meta;
        localVoiceMap = { ...(res.voice_map || {}) };
        localExcluded = Array.from(new Set(res.excluded_voices || []));
        setDirty(false);

        const count = (res.imported || []).length;
        const nc = (res.new_characters || []).length;
        const truncNote = res.truncated ? ' · ⚠ truncated tail skipped (kept in queue)' : '';
        const summary = `Saved ${count} chapter(s) · ${res.total_dialogues} dialogues${nc ? ` · +${nc} new char(s)` : ''}${truncNote}`;
        if (rep) {
          rep.classList.remove('hidden');
          rep.textContent = summary;
        }
        jsonBox.value = '';
        syncJson();
        await selectProject(projectId);
        await loadBatches();
        showToast(summary);
      } catch (e) {
        if (rep) {
          rep.classList.remove('hidden');
          rep.textContent = `Import error: ${e.message}`;
        }
        showToast(`Import error: ${e.message}`, 'error');
      }
    };

    $('dirImportBtn').onclick = () => runImport(jsonBox.value);
    $('extPasteImportBtn').onclick = async () => {
      try {
        const text = await navigator.clipboard.readText();
        jsonBox.value = text;
        syncJson();
        await runImport(text);
      } catch (e) {
        showToast('Clipboard blocked by browser — paste into the box below and click Import.', 'warning');
      }
    };

    const dz = $('extDropzone');
    const fi = $('extFileInput');
    const readFile = async (f) => {
      if (!f) return;
      const txt = await f.text();
      jsonBox.value = txt;
      syncJson();
      showToast(`Loaded ${f.name} — click Import`);
    };
    dz.onclick = () => fi.click();
    fi.onchange = () => readFile(fi.files[0]);
    dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('dragover'); };
    dz.ondragleave = () => dz.classList.remove('dragover');
    dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('dragover'); readFile(e.dataTransfer.files[0]); };

    loadBatches();
  };

  const renderQaBox = () => {
    const box = $('dirQaBox');
    if (!box) return;
    if (!lastQaData) {
      box.innerHTML = `<div class="dir-hint">Loading QA report…</div>`;
      return;
    }
    if (!lastQaData.has_report) {
      box.innerHTML = `<div class="qa-summary-bar"><span>No QA report for <strong>${esc(lastQaData.chapter_title)}</strong> yet.</span></div>`;
      return;
    }
    const r = lastQaData.report || {};
    const items = r.needs_review || [];
    const pillClass = items.length ? 'pill-warning' : 'pill-success';
    const head = `
      <div class="qa-summary-bar">
        <div><strong>${esc(lastQaData.chapter_title)}</strong> · <span class="font-mono">${r.total_segments || 0}</span> seg</div>
        <span class="pill ${pillClass} font-mono">${items.length ? `${items.length} NEEDS_REVIEW` : 'All clean'} · ${esc(r.qa_mode || 'fast')}</span>
      </div>`;
    if (!items.length) {
      box.innerHTML = head + `<div class="alert-success">All segments passed QA cleanly!</div>`;
      return;
    }
    const list = items.map(it => {
      const issues = (it.issues || []).map(tag => `<span class="pill pill-warning font-mono" style="font-size:10px;">${esc(tag)}</span>`).join('');
      return `
        <div class="qa-card">
          <div class="qa-card-head">
            <div><strong>#${it.index}</strong> <span class="pill pill-muted">${esc(it.speaker)}</span></div>
            <div style="display:flex;flex-wrap:wrap;gap:4px;">${issues}</div>
          </div>
          <div class="qa-diff">
            <div class="qa-diff-ref"><strong>REF:</strong> ${esc(it.text)}</div>
            <div class="qa-diff-asr"><strong>ASR:</strong> ${esc(it.metrics?.asr_text || '—')}</div>
          </div>
        </div>`;
    }).join('');
    box.innerHTML = head + list;
  };

  const loadQaForChapter = async (idx) => {
    lastQaData = null;
    renderQaBox();
    try {
      lastQaData = await api(`/api/projects/${encodeURIComponent(projectId)}/chapters/${idx}/qa`);
      renderQaBox();
    } catch (e) {
      const box = $('dirQaBox');
      if (box) box.innerHTML = `<div class="alert-warn">QA load error: ${esc(e.message)}</div>`;
    }
  };

  const renderQaTab = () => {
    const content = $('dirTabContent');
    content.innerHTML = `
      <div class="dir-section">
        <label class="dir-label">Chapter</label>
        <div class="dir-row">
          <select id="dirQaChapterSelect" class="select">${chapterOpts(selectedChapterIdx)}</select>
          <button type="button" id="dirQaRefreshBtn" class="btn">Refresh</button>
        </div>
      </div>
      <div id="dirQaBox" class="dir-stack"></div>
    `;
    $('dirQaChapterSelect').onchange = (e) => {
      selectedChapterIdx = parseInt(e.target.value, 10) || 0;
      loadQaForChapter(selectedChapterIdx);
    };
    $('dirQaRefreshBtn').onclick = () => loadQaForChapter(selectedChapterIdx);
    renderQaBox();
  };

  renderBodyShell();
  if (activeTab === 'qa') {
    loadQaForChapter(selectedChapterIdx);
  }
}
