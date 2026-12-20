// Voice Studio & Library drawer: preset auditioning, age/gender/lang/tags metadata,
// F0 profiling, and FFmpeg age-variant derivation.
// Uses globals provided by app.js: $, esc, api, state, fmtDuration, openDrawer, closeDrawer,
// refreshVoices, refreshGpuStatus, saveProjectEngineSettings, showToast.

async function openVoiceStudio() {
  await refreshVoices();
  const p = state.activeProject;
  const activeVoice = p?.voice || 'Default Voice';
  const modelPref = p?.model_type || 'turbo';
  let voiceSearch = '';

  const ageOptions = [
    ['unknown', 'Age: ?'],
    ['child', 'Child'],
    ['teen', 'Teen'],
    ['young_adult', 'Young Adult'],
    ['adult', 'Adult'],
    ['elder', 'Elder'],
  ];

  const renderVoiceCards = () => {
    const container = $('voiceCardsList');
    if (!container) return;
    const q = voiceSearch.trim().toLowerCase();
    const filtered = state.voices.filter(v =>
      !q
      || v.display_name.toLowerCase().includes(q)
      || v.name.toLowerCase().includes(q)
      || ((v.meta?.tags || []).join(' ').toLowerCase().includes(q))
    );
    if (!filtered.length) {
      container.innerHTML = `<div class="dir-hint" style="padding:16px 0;text-align:center;">No matching presets.</div>`;
      return;
    }
    container.innerHTML = filtered.map(v => {
      const active = v.name === activeVoice;
      const dur = fmtDuration(v.duration_sec);
      const info = v.meta || {};
      const gender = (info.gender || 'unknown').toLowerCase();
      const lang = (info.lang || 'en').toLowerCase();
      const age = (info.age || 'unknown').toLowerCase();
      const tagsStr = Array.isArray(info.tags) ? info.tags.join(', ') : '';
      const folderPill = v.folder ? `<span class="pill pill-muted font-mono" style="font-size:10px;">${esc(v.folder)}</span>` : '';
      const metaRow = v.is_default ? '' : `
        <div class="voice-meta-row">
          <div class="meta-toggle-group" data-meta-gender="${esc(v.name)}">
            ${[['male', 'M'], ['female', 'F'], ['unknown', '?']].map(([val, lbl]) =>
              `<button type="button" class="meta-toggle ${gender === val ? 'active' : ''}" data-val="${val}">${lbl}</button>`
            ).join('')}
          </div>
          <div class="meta-toggle-group" data-meta-lang="${esc(v.name)}">
            ${[['en', 'EN'], ['ru', 'RU']].map(([val, lbl]) =>
              `<button type="button" class="meta-toggle ${lang === val ? 'active' : ''}" data-val="${val}">${lbl}</button>`
            ).join('')}
          </div>
          <select class="select input-sm meta-age-sel" data-voice="${esc(v.name)}" style="width:110px;height:24px;font-size:11px;">
            ${ageOptions.map(([val, lbl]) => `<option value="${val}" ${age === val ? 'selected' : ''}>${lbl}</option>`).join('')}
          </select>
          <input type="text" class="input input-sm meta-tags-in" data-voice="${esc(v.name)}" value="${esc(tagsStr)}" placeholder="tags: warm, bright, stern…" style="flex:1;min-width:120px;height:24px;font-size:11px;" />
        </div>`;
      return `
        <div class="voice-card ${active ? 'active' : ''}">
          <div class="voice-card-top">
            <div class="voice-card-info">
              <div class="voice-card-title" title="${esc(v.name)}"><span>${esc(v.display_name)}</span>${folderPill}</div>
              <div class="voice-card-sub">
                <span>${v.is_default ? 'Built-in reference' : (dur ? `${dur} clip` : 'Custom preset')}</span>
                ${info.f0_hz ? `<span class="font-mono">${Math.round(info.f0_hz)} Hz</span>` : ''}
              </div>
            </div>
            <div class="voice-card-actions">
              <button type="button" data-test-voice="${esc(v.name)}" class="btn btn-sm test-voice-btn" title="Play last cached test (or generate if none)">Play</button>
              <button type="button" data-regen-voice="${esc(v.name)}" class="btn btn-sm regen-voice-btn" title="Generate a fresh test sample">↻</button>
              <button type="button" data-use-voice="${esc(v.name)}" class="btn btn-sm ${active ? 'btn-primary' : ''} use-voice-btn">${active ? 'Active' : 'Use'}</button>
            </div>
          </div>
          ${metaRow}
        </div>`;
    }).join('');

    container.querySelectorAll('.use-voice-btn').forEach(b => {
      b.onclick = async () => {
        if (!p) { showToast('Select a project first', 'warning'); return; }
        await saveProjectEngineSettings({ voice: b.dataset.useVoice });
        await openVoiceStudio();
        showToast(`Voice set to ${b.dataset.useVoice.replace(/\.(mp3|wav)$/i, '')}`);
      };
    });
    container.querySelectorAll('.test-voice-btn').forEach(b => {
      b.onclick = () => runVoicePreviewBtn(b, b.dataset.testVoice, false);
    });
    container.querySelectorAll('.regen-voice-btn').forEach(b => {
      b.onclick = () => runVoicePreviewBtn(b, b.dataset.regenVoice, true);
    });
    const saveMetaPatch = async (vName, patch, rerender = true) => {
      try {
        await api('/api/voices/meta', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ meta: { [vName]: patch } }),
        });
        const target = state.voices.find(x => x.name === vName);
        if (target) target.meta = { ...(target.meta || {}), ...patch };
        if (rerender) renderVoiceCards();
        showToast(`Updated metadata for ${vName.replace(/\.(mp3|wav)$/i, '')}`);
      } catch (e) {
        showToast(e.message, 'error');
      }
    };
    container.querySelectorAll('[data-meta-gender] .meta-toggle').forEach(btn => {
      btn.onclick = () => saveMetaPatch(btn.closest('[data-meta-gender]').dataset.metaGender, { gender: btn.dataset.val });
    });
    container.querySelectorAll('[data-meta-lang] .meta-toggle').forEach(btn => {
      btn.onclick = () => saveMetaPatch(btn.closest('[data-meta-lang]').dataset.metaLang, { lang: btn.dataset.val });
    });
    container.querySelectorAll('.meta-age-sel').forEach(sel => {
      sel.onchange = () => saveMetaPatch(sel.dataset.voice, { age: sel.value }, false);
    });
    container.querySelectorAll('.meta-tags-in').forEach(inp => {
      const commit = () => {
        const tags = inp.value.split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
        saveMetaPatch(inp.dataset.voice, { tags }, false);
      };
      inp.onchange = commit;
    });
  };

  const deriveSrcOpts = state.voices
    .filter(v => !v.is_default)
    .map(v => `<option value="${esc(v.name)}">${esc(v.display_name)}</option>`)
    .join('');

  openDrawer(
    'Voice Studio & Library',
    'Tag gender, age & style, audition voices, create age variants, or clone a 5–15s clip',
    `
      <div class="dir-stack">
        <div id="voiceSampleBox" class="sticky-preview hidden">
          <div class="sticky-preview-head">
            <span id="voiceSampleLabel"></span>
            <button type="button" id="voiceSampleClose" class="btn btn-ghost btn-icon-sm">×</button>
          </div>
          <audio id="voiceSampleAudio" controls></audio>
        </div>
        <div class="dir-row">
          <div class="search-wrap" style="flex:1;">
            <svg class="search-icon" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z"/></svg>
            <input id="voiceSearchInput" type="text" class="input input-sm search-input" placeholder="Search presets or tags…" />
          </div>
          <button type="button" id="profileAllVoicesBtn" class="btn btn-sm" title="Compute missing F0 pitch for all presets">Profile F0</button>
          <select id="voiceTestModel" class="select" style="width:auto;height:28px;font-size:12px;">
            <option value="turbo" ${modelPref === 'turbo' ? 'selected' : ''}>Turbo (350M)</option>
            <option value="original" ${modelPref === 'original' ? 'selected' : ''}>Original (500M)</option>
          </select>
        </div>
        <div id="voiceCardsList" style="display:flex;flex-direction:column;gap:8px;"></div>

        <div style="padding-top:14px;border-top:1px solid var(--border);display:flex;flex-direction:column;gap:10px;">
          <strong style="font-size:12.5px;">Create Age Variant (FFmpeg Formant-Safe)</strong>
          <div class="dir-row">
            <select id="deriveSrcSelect" class="select input-sm" style="flex:1;">${deriveSrcOpts}</select>
            <select id="deriveStyleSelect" class="select input-sm" style="width:165px;">
              <option value="child_girl">Child Girl (+2.8 st)</option>
              <option value="teen_girl">Teen Girl (+1.5 st)</option>
              <option value="elder_female">Elder Female (-2.0 st)</option>
              <option value="child_boy">Child Boy (+3.5 st)</option>
              <option value="elder_male">Elder Male (-2.2 st)</option>
            </select>
          </div>
          <div class="dir-row">
            <input id="deriveOutName" type="text" placeholder="Variant name (e.g., child_girl_bright)" class="input input-sm" style="flex:1;" />
            <button type="button" id="deriveCreateBtn" class="btn btn-sm btn-primary">Create Variant</button>
          </div>
        </div>

        <div style="padding-top:14px;border-top:1px solid var(--border);display:flex;flex-direction:column;gap:10px;">
          <strong style="font-size:12.5px;">Clone New Voice Preset</strong>
          <div id="presetDropzone" class="dropzone" style="padding:14px;">
            <div id="presetFileLabel" style="font-size:12px;color:var(--muted-foreground);">Drop a .wav or .mp3 reference clip here (5–15s) or click to browse</div>
            <input id="presetFileInput" type="file" accept=".wav,.mp3" class="hidden" />
          </div>
          <div style="display:flex;gap:8px;">
            <input id="newPresetName" type="text" placeholder="Preset name (e.g., British Narrator)" class="input" style="flex:1;" />
            <button id="saveNewPresetBtn" class="btn btn-primary">Save Preset</button>
          </div>
        </div>
      </div>
    `,
    `<button id="closeVoiceBtn" class="btn">Done</button>`,
    { wide: true }
  );

  $('closeVoiceBtn').onclick = closeDrawer;
  $('voiceSampleClose').onclick = () => {
    $('voiceSampleAudio').pause();
    $('voiceSampleBox').classList.add('hidden');
  };
  $('voiceSearchInput').oninput = (e) => {
    voiceSearch = e.target.value;
    renderVoiceCards();
  };
  $('profileAllVoicesBtn').onclick = async () => {
    const btn = $('profileAllVoicesBtn');
    btn.disabled = true;
    btn.textContent = 'Profiling…';
    try {
      const res = await api('/api/voices/profile-all', { method: 'POST' });
      await openVoiceStudio();
      showToast(`Profiled F0 for ${res.updated} preset(s)`);
    } catch (e) {
      showToast(e.message, 'error');
      btn.disabled = false;
      btn.textContent = 'Profile F0';
    }
  };
  $('deriveCreateBtn').onclick = async () => {
    const src = $('deriveSrcSelect').value;
    const style = $('deriveStyleSelect').value;
    const outName = ($('deriveOutName').value || '').trim() || `${style}_variant`;
    if (!src) return;
    const btn = $('deriveCreateBtn');
    btn.disabled = true;
    btn.textContent = 'Creating…';
    try {
      const created = await api('/api/voices/derive', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ src_preset: src, out_name: outName, preset_style: style }),
      });
      await openVoiceStudio();
      showToast(`Created derived preset "${created.name}" (${created.meta?.f0_hz || '?'} Hz)`);
    } catch (e) {
      showToast(e.message, 'error');
      btn.disabled = false;
      btn.textContent = 'Create Variant';
    }
  };

  let chosenPresetFile = null;
  const pDz = $('presetDropzone');
  const pFi = $('presetFileInput');
  const pickPreset = (f) => {
    if (!f) return;
    chosenPresetFile = f;
    $('presetFileLabel').textContent = `Selected: ${f.name}`;
    if (!$('newPresetName').value.trim()) {
      $('newPresetName').value = f.name.replace(/\.(wav|mp3)$/i, '');
    }
  };
  pDz.onclick = () => pFi.click();
  pFi.onchange = () => pickPreset(pFi.files[0]);
  pDz.ondragover = (e) => { e.preventDefault(); pDz.classList.add('dragover'); };
  pDz.ondragleave = () => pDz.classList.remove('dragover');
  pDz.ondrop = (e) => { e.preventDefault(); pDz.classList.remove('dragover'); pickPreset(e.dataTransfer.files[0]); };

  const runVoicePreviewBtn = async (b, vName, forceFresh) => {
    const mType = $('voiceTestModel').value;
    const origText = b.textContent;
    b.disabled = true;
    b.textContent = '…';
    try {
      const res = await api('/api/voices/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset_name: vName, model_type: mType, force: forceFresh }),
      });
      $('voiceSampleBox').classList.remove('hidden');
      const tag = res.cached ? 'cached' : 'fresh';
      $('voiceSampleLabel').textContent = `Sample (${tag}): ${vName.replace(/\.(mp3|wav)$/i, '')} (${mType})`;
      $('voiceSampleAudio').src = res.audio_url;
      $('voiceSampleAudio').play().catch(() => {});
      if (!res.cached) refreshGpuStatus();
    } catch (e) {
      showToast(e.message, 'error');
    } finally {
      b.disabled = false;
      b.textContent = origText;
    }
  };

  $('saveNewPresetBtn').onclick = async () => {
    const file = chosenPresetFile || pFi.files[0];
    const name = $('newPresetName').value.trim();
    if (!file || !name) { showToast('Choose a .wav/.mp3 file and enter a preset name', 'warning'); return; }
    const fd = new FormData();
    fd.append('preset_name', name);
    fd.append('file', file);
    try {
      const created = await api('/api/voices/presets', { method: 'POST', body: fd });
      if (p) await saveProjectEngineSettings({ voice: created.name });
      await openVoiceStudio();
      showToast(`Saved preset "${created.display_name}"`);
    } catch (e) {
      showToast(e.message, 'error');
    }
  };

  renderVoiceCards();
}
