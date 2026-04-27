/* ════════════════════════════════════════════════════════════
   AntiFraud CRM — Frontend v2
   Dataset: Kaggle Fraud Detection Transactions Dataset
════════════════════════════════════════════════════════════ */
const API = window.location.origin;
const charts = {};

const sortState = {
  tx:    { col: 'timestamp', dir: 'desc' },
  fraud: { col: 'timestamp', dir: 'desc' },
};

// ── Router ────────────────────────────────────────────────────
function navigate(page) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById(`page-${page}`)?.classList.add('active');
  document.querySelector(`[data-page="${page}"]`)?.classList.add('active');
  if (page === 'transactions') loadTransactions(1);
  if (page === 'fraud')        loadFraud(1);
  if (page === 'dashboard')    loadDashboard();
  if (page === 'eda')          loadEDA();
  if (page === 'upload')       loadEtlLogs();
  if (page === 'ml')           loadMlPage();
}
document.querySelectorAll('.nav-item').forEach(el =>
  el.addEventListener('click', e => { e.preventDefault(); navigate(el.dataset.page); })
);

// ── API Status ────────────────────────────────────────────────
async function checkApiStatus() {
  try {
    const data = await fetch(`${API}/api/dashboard/stats`).then(r => r.json());
    document.getElementById('api-dot').className = 'status-dot online';
    document.getElementById('api-status').textContent = 'System online';
    document.getElementById('fraud-badge').textContent = fmtNum(data.fraud_transactions || 0);
  } catch {
    document.getElementById('api-dot').className = 'status-dot error';
    document.getElementById('api-status').textContent = 'No connection';
  }
}

// ── Filter options ────────────────────────────────────────────
async function loadFilterOptions() {
  try {
    const opts = await fetch(`${API}/api/filter-options`).then(r => r.json());

    const fillSelect = (id, values) => {
      const sel = document.getElementById(id);
      if (!sel) return;
      while (sel.options.length > 1) sel.remove(1);
      values.forEach(v => {
        const o = document.createElement('option');
        o.value = v; o.textContent = v; sel.appendChild(o);
      });
    };

    ['f-location', 'ff-location'].forEach(id => fillSelect(id, opts.locations || []));
    ['f-tx-type',  'ff-tx-type' ].forEach(id => fillSelect(id, opts.transaction_types || []));
    fillSelect('f-category', opts.merchant_categories || []);
  } catch(e) { console.warn('loadFilterOptions:', e); }
}

// ── Helpers ───────────────────────────────────────────────────
const fmtNum  = n  => (n == null || n === '') ? '—' : Number(n).toLocaleString('en-US');
const fmtDate = s  => s ? s.replace('T',' ').slice(0,16) : '—';
const fmtAmt  = n  => n == null ? '—' : '$' + Number(n).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
const pctBar  = v  => {
  const p = Math.min(Math.max(Number(v||0)*100, 0), 100);
  const cls = p >= 70 ? 'risk-high' : p >= 40 ? 'risk-mid' : 'risk-low';
  return `<div class="risk-bar-wrap"><div class="risk-bar ${cls}" style="width:${p.toFixed(0)}%"></div><span class="risk-val">${Number(v||0).toFixed(3)}</span></div>`;
};

const fraudBadge = v => v
  ? `<span class="badge badge-red">FRAUD</span>`
  : `<span class="badge badge-green">OK</span>`;

const shortId = id => id
  ? `<span class="tx-id" title="${id}">${String(id).slice(0,14)}…</span>` : '—';

const txTypeBadge = t => {
  const m = { 'Online':'badge-blue', 'POS':'badge-green', 'ATM Withdrawal':'badge-yellow', 'Bank Transfer':'badge-gray' };
  return `<span class="badge ${m[t]||'badge-gray'}">${t||'—'}</span>`;
};
const authBadge = a => {
  const m = { 'Biometric':'badge-green', 'OTP':'badge-blue', 'Password':'badge-yellow', 'PIN':'badge-gray' };
  return `<span class="badge ${m[a]||'badge-gray'}">${a||'—'}</span>`;
};

// ── Filter params ─────────────────────────────────────────────
function getTxParams() {
  const p = new URLSearchParams();
  const v = id => document.getElementById(id)?.value.trim()||'';
  if (v('f-tx-id'))    p.set('transaction_id', v('f-tx-id'));
  if (v('f-user-id'))  p.set('user_id', v('f-user-id'));
  if (v('f-location')) p.set('location', v('f-location'));
  if (v('f-tx-type'))  p.set('transaction_type', v('f-tx-type'));
  if (v('f-category')) p.set('merchant_category', v('f-category'));
  if (v('f-date-from')) p.set('date_from', v('f-date-from'));
  if (v('f-date-to'))   p.set('date_to', v('f-date-to'));
  p.set('sort_by',  sortState.tx.col);
  p.set('sort_dir', sortState.tx.dir);
  return p;
}

function getFraudParams() {
  const p = new URLSearchParams();
  p.set('fraud_only','true');
  const v = id => document.getElementById(id)?.value.trim()||'';
  if (v('ff-tx-id'))    p.set('transaction_id', v('ff-tx-id'));
  if (v('ff-user-id'))  p.set('user_id', v('ff-user-id'));
  if (v('ff-location')) p.set('location', v('ff-location'));
  if (v('ff-tx-type'))  p.set('transaction_type', v('ff-tx-type'));
  p.set('sort_by',  sortState.fraud.col);
  p.set('sort_dir', sortState.fraud.dir);
  return p;
}

// ── Sort ──────────────────────────────────────────────────────
function sortBy(table, col) {
  const s = sortState[table];
  s.dir = (s.col === col && s.dir === 'desc') ? 'asc' : 'desc';
  s.col = col;
  const pageId = table === 'tx' ? 'page-transactions' : 'page-fraud';
  document.querySelectorAll(`#${pageId} .sort-th`).forEach(th => {
    th.classList.remove('sort-active');
    const icon = th.querySelector('.sort-icon');
    if (icon) icon.textContent = ' ↕';
  });
  const activeTh = document.querySelector(`#${pageId} [data-col="${col}"]`);
  if (activeTh) {
    activeTh.classList.add('sort-active');
    const icon = activeTh.querySelector('.sort-icon');
    if (icon) icon.textContent = s.dir === 'asc' ? ' ↑' : ' ↓';
  }
  if (table === 'tx')    loadTransactions(1);
  if (table === 'fraud') loadFraud(1);
}

// ── Upload ────────────────────────────────────────────────────
document.getElementById('drop-zone').addEventListener('dragover', e => {
  e.preventDefault(); e.currentTarget.classList.add('dragover');
});
document.getElementById('drop-zone').addEventListener('dragleave', e =>
  e.currentTarget.classList.remove('dragover')
);
document.getElementById('drop-zone').addEventListener('drop', e => {
  e.preventDefault(); e.currentTarget.classList.remove('dragover');
  const f = e.dataTransfer.files[0];
  if (f?.name.endsWith('.csv')) uploadFile(f);
});
document.getElementById('csv-input').addEventListener('change', e => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
  e.target.value = '';
});

async function uploadFile(file) {
  const prog = document.getElementById('etl-progress');
  const res  = document.getElementById('etl-result');
  prog.style.display = 'block'; res.style.display = 'none';
  res.className = 'etl-result';
  setStage('extract','active'); setProgress(20);
  const fd = new FormData(); fd.append('file', file);
  setTimeout(() => { setStage('extract','done'); setStage('transform','active'); setProgress(55); }, 800);
  try {
    const data = await fetch(`${API}/api/upload`,{method:'POST',body:fd}).then(r=>r.json());
    setStage('transform','done'); setStage('load','active'); setProgress(85);
    setTimeout(() => {
      setStage('load','done'); setProgress(100);
      if (data.status === 'success') {
        res.className='etl-result success';
        res.innerHTML=`
          <div style="font-family:'Unbounded',sans-serif;font-size:14px;color:var(--green);margin-bottom:16px">
            ✅ ETL Complete — ${file.name}
          </div>
          <div class="result-grid">
            <div class="result-item"><div class="result-label">Total rows</div><div class="result-val">${fmtNum(data.total_rows)}</div></div>
            <div class="result-item"><div class="result-label">Valid</div><div class="result-val green">${fmtNum(data.valid_rows)}</div></div>
            <div class="result-item"><div class="result-label">Removed</div><div class="result-val">${fmtNum(data.invalid_rows)}</div></div>
            <div class="result-item"><div class="result-label">Fraud</div><div class="result-val red">${fmtNum(data.fraud_detected)}</div></div>
            <div class="result-item"><div class="result-label">Inserted</div><div class="result-val green">${fmtNum(data.inserted)}</div></div>
            <div class="result-item"><div class="result-label">Skipped</div><div class="result-val">${fmtNum(data.skipped)}</div></div>
          </div>`;
      } else {
        res.className='etl-result error';
        res.innerHTML=`<div style="color:var(--red)">❌ Error: ${data.error||'Unknown'}</div>`;
      }
      res.style.display='block';
      loadEtlLogs(); checkApiStatus(); loadFilterOptions();
    }, 600);
  } catch(e) {
    res.className='etl-result error';
    res.innerHTML=`<div style="color:var(--red)">❌ Connection error: ${e.message}</div>`;
    res.style.display='block'; setProgress(0);
  }
}

const setStage    = (id,s) => { const el=document.getElementById(`stage-${id}`); if(el) el.className=`etl-stage ${s}`; };
const setProgress = p => document.getElementById('progress-bar').style.width = p+'%';

async function loadEtlLogs() {
  try {
    const logs = await fetch(`${API}/api/etl/logs`).then(r=>r.json());
    const c = document.getElementById('etl-logs-table');
    if (!logs.length) { c.innerHTML=`<div class="empty-state"><p>No uploads yet</p></div>`; return; }
    c.innerHTML = logs.map(l=>`
      <div class="etl-log-row">
        <span class="etl-log-file">📄 ${l.filename}</span>
        <span class="etl-log-meta">${fmtNum(l.total_rows)} rows</span>
        <span class="etl-log-meta">${fmtNum(l.fraud_detected)} fraud</span>
        <span class="badge ${l.status==='success'?'badge-green':l.status==='running'?'badge-yellow':'badge-red'}">${l.status}</span>
        <span class="etl-log-meta">${fmtDate(l.started_at)}</span>
      </div>`).join('');
  } catch {}
}

// ── Transactions ──────────────────────────────────────────────
async function loadTransactions(page=1) {
  const params = getTxParams();
  params.set('page', page);
  params.set('per_page', 20);
  document.getElementById('tx-body').innerHTML =
    `<tr><td colspan="10" style="text-align:center;padding:40px;color:var(--text3)">⏳ Loading…</td></tr>`;
  try {
    const data = await fetch(`${API}/api/transactions?${params}`).then(r=>r.json());
    renderTxTable(data, page);
  } catch(e) {
    document.getElementById('tx-body').innerHTML =
      `<tr><td colspan="10" style="color:var(--red);text-align:center;padding:40px">Error: ${e.message}</td></tr>`;
  }
}

function renderTxTable(data, page) {
  const tbody = document.getElementById('tx-body');
  const count = document.getElementById('tx-count');
  if (!data.data?.length) {
    tbody.innerHTML=`<tr><td colspan="10"><div class="empty-state"><p>No transactions found</p></div></td></tr>`;
    document.getElementById('tx-pagination').innerHTML='';
    count.textContent='0 records'; return;
  }
  count.textContent = `${fmtNum(data.total)} records`;
  tbody.innerHTML = data.data.map(tx=>`
    <tr class="${tx.fraud_label?'fraud-row':''}">
      <td>${shortId(tx.transaction_id)}</td>
      <td><code style="font-size:11px">${tx.user_id||'—'}</code></td>
      <td style="font-weight:600;color:${tx.fraud_label?'var(--red)':'var(--text)'}">
        ${fmtAmt(tx.transaction_amount)}</td>
      <td>${txTypeBadge(tx.transaction_type)}</td>
      <td>${tx.merchant_category||'—'}</td>
      <td>${tx.location||'—'}</td>
      <td>${tx.device_type||'—'}</td>
      <td>${pctBar(tx.risk_score)}</td>
      <td style="color:var(--text2)">${fmtDate(tx.timestamp)}</td>
      <td>${fraudBadge(tx.fraud_label)}</td>
    </tr>`).join('');
  renderPagination('tx-pagination', data.page, data.pages, data.total, loadTransactions);
}

function searchTransactions() { loadTransactions(1); }

function clearFilters(type) {
  if (type==='tx') {
    ['f-tx-id','f-user-id','f-date-from','f-date-to'].forEach(id=>{
      const el=document.getElementById(id); if(el) el.value='';
    });
    ['f-location','f-tx-type','f-category'].forEach(id=>{
      const el=document.getElementById(id); if(el) el.value='';
    });
    loadTransactions(1);
  } else {
    ['ff-tx-id','ff-user-id'].forEach(id=>{ const el=document.getElementById(id); if(el) el.value=''; });
    ['ff-location','ff-tx-type'].forEach(id=>{ const el=document.getElementById(id); if(el) el.value=''; });
    loadFraud(1);
  }
}

// ── Fraud ─────────────────────────────────────────────────────
async function loadFraud(page=1) {
  const params = getFraudParams();
  params.set('page', page);
  params.set('per_page', 20);
  document.getElementById('fraud-body').innerHTML =
    `<tr><td colspan="9" style="text-align:center;padding:40px;color:var(--text3)">⏳ Loading…</td></tr>`;
  try {
    const data = await fetch(`${API}/api/transactions?${params}`).then(r=>r.json());
    renderFraudTable(data, page);
  } catch {}
}

function renderFraudTable(data, page) {
  const tbody = document.getElementById('fraud-body');
  const count = document.getElementById('fraud-count');
  if (!data.data?.length) {
    tbody.innerHTML=`<tr><td colspan="9"><div class="empty-state"><p>No fraud cases found</p></div></td></tr>`;
    document.getElementById('fraud-pagination').innerHTML='';
    count.textContent='0 records'; return;
  }
  count.textContent = `${fmtNum(data.total)} records`;
  tbody.innerHTML = data.data.map(tx=>`
    <tr class="fraud-row">
      <td>${shortId(tx.transaction_id)}</td>
      <td><code style="font-size:11px">${tx.user_id||'—'}</code></td>
      <td style="font-weight:600;color:var(--red)">${fmtAmt(tx.transaction_amount)}</td>
      <td>${txTypeBadge(tx.transaction_type)}</td>
      <td>${tx.merchant_category||'—'}</td>
      <td>${tx.location||'—'}</td>
      <td>${pctBar(tx.risk_score)}</td>
      <td>${authBadge(tx.authentication_method)}</td>
      <td style="color:var(--text2)">${fmtDate(tx.timestamp)}</td>
    </tr>`).join('');
  renderPagination('fraud-pagination', data.page, data.pages, data.total, loadFraud);
}

function searchFraud() { loadFraud(1); }

// ── CSV Export ────────────────────────────────────────────────
function downloadCSV(btnId) {
  const btn = document.getElementById(btnId); if (!btn) return;
  const params = btnId==='btn-export-fraud' ? getFraudParams() : getTxParams();
  params.set('page', 1); params.set('per_page', 99999);
  const orig = btn.innerHTML; btn.innerHTML='⏳ Preparing…'; btn.disabled=true;
  fetch(`${API}/api/transactions?${params}`)
    .then(r=>r.json())
    .then(data=>{
      if (!data.data?.length){ alert('No data to export'); return; }
      const cols = ['transaction_id','user_id','transaction_amount','transaction_type',
        'timestamp','account_balance','device_type','location','merchant_category',
        'ip_address_flag','previous_fraudulent_activity','daily_transaction_count',
        'avg_transaction_amount_7d','failed_transaction_count_7d','card_type',
        'card_age','transaction_distance','authentication_method','risk_score',
        'is_weekend','fraud_label'];
      const esc = v => { const s=String(v??'').replace(/"/g,'""'); return s.includes(',')||s.includes('"')||s.includes('\n')?`"${s}"`:s; };
      const csv = '\uFEFF' + [cols.join(','), ...data.data.map(r=>cols.map(c=>esc(r[c])).join(','))].join('\n');
      const a = Object.assign(document.createElement('a'),{
        href: URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'})),
        download: `fraud_transactions_${new Date().toISOString().slice(0,10)}.csv`,
      });
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
    })
    .catch(e=>alert('Error: '+e.message))
    .finally(()=>{ btn.innerHTML=orig; btn.disabled=false; });
}

// ── Pagination ────────────────────────────────────────────────
function renderPagination(id, page, pages, total, fn) {
  const c = document.getElementById(id); if (!c) return;
  if (pages<=1){ c.innerHTML=''; return; }
  let h=`<span class="pagination-info">Total: ${fmtNum(total)}</span>`;
  h+=`<button ${page<=1?'disabled':''} onclick="${fn.name}(${page-1})">←</button>`;
  const s=Math.max(1,page-2), e=Math.min(pages,page+2);
  if(s>1){h+=`<button onclick="${fn.name}(1)">1</button>`;if(s>2)h+=`<span style="color:var(--text3);padding:0 4px">…</span>`;}
  for(let i=s;i<=e;i++) h+=`<button class="${i===page?'active':''}" onclick="${fn.name}(${i})">${i}</button>`;
  if(e<pages){if(e<pages-1)h+=`<span style="color:var(--text3);padding:0 4px">…</span>`;h+=`<button onclick="${fn.name}(${pages})">${pages}</button>`;}
  h+=`<button ${page>=pages?'disabled':''} onclick="${fn.name}(${page+1})">→</button>`;
  c.innerHTML=h;
}

// ── Dashboard ─────────────────────────────────────────────────
async function loadDashboard() {
  await Promise.all([
    loadKPIs(), loadByDate(), loadByLocation(), loadByTxType(),
    loadByCategory(), loadByDevice(), loadByCardType(),
    loadByAuth(), loadByHour(), loadRiskDist(),
  ]);
}

async function loadKPIs() {
  try {
    const d = await fetch(`${API}/api/dashboard/stats`).then(r=>r.json());
    document.getElementById('kpi-total').textContent       = fmtNum(d.total_transactions);
    document.getElementById('kpi-fraud').textContent       = fmtNum(d.fraud_transactions);
    document.getElementById('kpi-rate').textContent        = d.fraud_rate+'%';
    document.getElementById('kpi-clients').textContent     = fmtNum(d.unique_users);
    document.getElementById('kpi-amount').textContent      = fmtAmt(d.total_amount);
    document.getElementById('kpi-fraud-amount').textContent= fmtAmt(d.fraud_amount);
    document.getElementById('kpi-risk').textContent        = Number(d.avg_risk_score||0).toFixed(4);
    document.getElementById('kpi-risk-fraud').textContent  = Number(d.avg_risk_score_fraud||0).toFixed(4);
    document.getElementById('fraud-badge').textContent     = fmtNum(d.fraud_transactions);
  } catch {}
}

async function loadByDate() {
  const days = document.getElementById('days-select')?.value||90;
  try {
    const data = await fetch(`${API}/api/dashboard/by_date?days=${days}`).then(r=>r.json());
    renderChart('chart-by-date','line',data.map(d=>d.date),[
      {label:'Total',data:data.map(d=>d.total),borderColor:'#4f8ef7',backgroundColor:'#4f8ef715',tension:0.4,fill:true},
      {label:'Fraud',data:data.map(d=>d.fraud),borderColor:'#ff3d57',backgroundColor:'#ff3d5715',tension:0.4,fill:true},
    ]);
  } catch {}
}

async function loadByLocation() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_location`).then(r=>r.json());
    const pcts = data.map(d=>d.total>0?+((d.fraud/d.total)*100).toFixed(1):0);
    renderChart('chart-by-location','bar',data.map(d=>d.location),[
      {label:'Total',data:data.map(d=>d.total),backgroundColor:'#4f8ef777',yAxisID:'y'},
      {label:'Fraud',data:data.map(d=>d.fraud),backgroundColor:'#ff3d5777',yAxisID:'y'},
      {label:'Fraud %',data:pcts,backgroundColor:'#ffc93c99',yAxisID:'y2',
        type:'line',borderColor:'#ffc93c',borderWidth:2,pointRadius:3,fill:false},
    ],{indexAxis:'y', dualAxis:true});
  } catch {}
}

async function loadByTxType() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_transaction_type`).then(r=>r.json());
    const total = data.reduce((s,d)=>s+d.total,0);
    const labels = data.map(d=>`${d.transaction_type} (${total>0?((d.total/total)*100).toFixed(1):0}%)`);
    renderChart('chart-by-tx-type','doughnut',labels,
      [{data:data.map(d=>d.total),backgroundColor:PALETTE}],{showPct:true});
  } catch {}
}

async function loadByCategory() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_merchant_category`).then(r=>r.json());
    const pcts = data.map(d=>d.total>0?+((d.fraud/d.total)*100).toFixed(1):0);
    renderChart('chart-by-category','bar',data.map(d=>d.merchant_category),[
      {label:'Total',data:data.map(d=>d.total),backgroundColor:'#4f8ef777',yAxisID:'y'},
      {label:'Fraud',data:data.map(d=>d.fraud),backgroundColor:'#ff3d5777',yAxisID:'y'},
      {label:'Fraud %',data:pcts,backgroundColor:'#ffc93c99',yAxisID:'y2',
        type:'line',borderColor:'#ffc93c',borderWidth:2,pointRadius:3,fill:false},
    ],{dualAxis:true});
  } catch {}
}

async function loadByDevice() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_device`).then(r=>r.json());
    const total = data.reduce((s,d)=>s+d.total,0);
    const labels = data.map(d=>`${d.device_type} (${total>0?((d.total/total)*100).toFixed(1):0}%)`);
    renderChart('chart-by-device','doughnut',labels,
      [{data:data.map(d=>d.total),backgroundColor:PALETTE}],{showPct:true});
  } catch {}
}

async function loadByCardType() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_card_type`).then(r=>r.json());
    const pcts = data.map(d=>d.total>0?+((d.fraud/d.total)*100).toFixed(1):0);
    renderChart('chart-by-card','bar',data.map(d=>d.card_type),[
      {label:'Total',data:data.map(d=>d.total),backgroundColor:'#4f8ef777'},
      {label:'Fraud',data:data.map(d=>d.fraud),backgroundColor:'#ff3d5777'},
    ]);
  } catch {}
}

async function loadByAuth() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_auth_method`).then(r=>r.json());
    const total = data.reduce((s,d)=>s+d.total,0);
    const labels = data.map(d=>`${d.authentication_method}`);
    const pcts = data.map(d=>d.total>0?+((d.fraud/d.total)*100).toFixed(1):0);
    renderChart('chart-by-auth','bar',labels,[
      {label:'Total',data:data.map(d=>d.total),backgroundColor:'#4f8ef777'},
      {label:'Fraud %',data:pcts,backgroundColor:'#ff3d5777',
        type:'line',borderColor:'#ff3d57',borderWidth:2,pointRadius:4,fill:false,yAxisID:'y2'},
    ],{dualAxis:true});
  } catch {}
}

async function loadByHour() {
  try {
    const data = await fetch(`${API}/api/dashboard/by_hour`).then(r=>r.json());
    const labels = Array.from({length:24},(_,i)=>`${i}:00`);
    const tots = new Array(24).fill(0), frds = new Array(24).fill(0);
    data.forEach(d=>{ tots[d.hour]=d.total; frds[d.hour]=d.fraud; });
    renderChart('chart-by-hour','bar',labels,[
      {label:'Total',data:tots,backgroundColor:'#4f8ef744'},
      {label:'Fraud',data:frds,backgroundColor:'#ff3d5766'},
    ]);
  } catch {}
}

async function loadRiskDist() {
  try {
    const data = await fetch(`${API}/api/dashboard/risk_distribution`).then(r=>r.json());
    renderChart('chart-risk-dist','bar',data.map(d=>d.bucket),[
      {label:'Total',data:data.map(d=>d.count),backgroundColor:'#4f8ef766'},
      {label:'Fraud',data:data.map(d=>d.fraud),backgroundColor:'#ff3d5766'},
    ]);
  } catch {}
}

// ── EDA ───────────────────────────────────────────────────────
async function loadEDA() {
  try {
    const [summary, dist] = await Promise.all([
      fetch(`${API}/api/eda/summary`).then(r=>r.json()),
      fetch(`${API}/api/eda/amount_distribution`).then(r=>r.json()),
    ]);
    const s = summary.amount_stats;
    document.getElementById('eda-amount-stats').innerHTML=[
      ['MIN',fmtAmt(s.min)],['MAX',fmtAmt(s.max)],['MEAN',fmtAmt(s.mean)],
      ['P25',fmtAmt(s.p25)],['MEDIAN',fmtAmt(s.p50)],['P75',fmtAmt(s.p75)],
      ['P95',fmtAmt(s.p95)],['P99',fmtAmt(s.p99)],['COUNT',fmtNum(s.count)],
    ].map(([k,v])=>`<div class="stat-cell"><div class="stat-key">${k}</div><div class="stat-val">${v}</div></div>`).join('');

    renderChart('chart-amount-dist','bar',dist.map(d=>d.bucket),[
      {label:'Total',data:dist.map(d=>d.count),backgroundColor:'#4f8ef766'},
      {label:'Fraud',data:dist.map(d=>d.fraud),backgroundColor:'#ff3d5766'},
    ]);

    const ld = summary.location_fraud_rates;
    renderChart('chart-location-fraud-rate','bar',ld.map(d=>d.location),[{
      label:'Fraud Rate %',
      data:ld.map(d=>d.fraud_rate),
      backgroundColor:ld.map(d=>d.fraud_rate>35?'#ff3d5788':'#4f8ef788'),
    }],{indexAxis:'y'});

    const ad = summary.auth_fraud_rates;
    renderChart('chart-auth-fraud-rate','bar',ad.map(d=>d.authentication_method),[{
      label:'Fraud Rate %',
      data:ad.map(d=>d.fraud_rate),
      backgroundColor:ad.map(d=>d.fraud_rate>35?'#ff3d5788':'#00ff8788'),
    }]);

    const tc = summary.top_users;
    document.getElementById('top-users-table').innerHTML=`
      <table class="mini-table">
        <thead><tr><th>#</th><th>User ID</th><th>Transactions</th><th>Fraud</th><th>Total Volume</th><th>Avg Risk</th></tr></thead>
        <tbody>${tc.map((u,i)=>`
          <tr>
            <td style="color:var(--text3)">${i+1}</td>
            <td><code>${u.user_id}</code></td>
            <td>${fmtNum(u.tx_count)}</td>
            <td>${u.fraud_count>0?`<span class="badge badge-red">${fmtNum(u.fraud_count)}</span>`:'<span class="badge badge-green">0</span>'}</td>
            <td>${fmtAmt(u.total_amount)}</td>
            <td>${Number(u.avg_risk||0).toFixed(4)}</td>
          </tr>`).join('')}
        </tbody>
      </table>`;
  } catch(e) { console.error('EDA:', e); }
}

// ── ML ────────────────────────────────────────────────────────
async function loadMlPage() {
  await loadMlInfo();
  await loadMlHistory();
}

async function loadMlInfo() {
  try {
    const info = await fetch(`${API}/api/ml/info`).then(r=>r.json());
    const el = document.getElementById('ml-model-info');
    if (info.status === 'no_model') {
      el.innerHTML=`<div class="empty-state"><p>No trained model yet.<br>Upload data and click <b>Retrain Model</b>.</p></div>`;
      return;
    }
    el.innerHTML=`
      <div class="ml-metrics">
        <div class="ml-metric"><div class="ml-metric-label">Version</div><div class="ml-metric-val">${info.version||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">Algorithm</div><div class="ml-metric-val">${info.algorithm||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">ROC-AUC</div><div class="ml-metric-val green">${info.roc_auc||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">F1 Score</div><div class="ml-metric-val">${info.f1||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">Precision</div><div class="ml-metric-val">${info.precision||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">Recall</div><div class="ml-metric-val">${info.recall||'—'}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">Train size</div><div class="ml-metric-val">${fmtNum(info.n_train)}</div></div>
        <div class="ml-metric"><div class="ml-metric-label">Trained at</div><div class="ml-metric-val" style="font-size:11px">${fmtDate(info.trained_at)}</div></div>
      </div>`;
  } catch(e) {
    document.getElementById('ml-model-info').innerHTML=`<div style="color:var(--red)">Failed to load model info</div>`;
  }
}

let _retrainPoll = null;
async function triggerRetrain() {
  const btn = document.getElementById('btn-retrain');
  const statusEl = document.getElementById('ml-training-status');
  btn.disabled = true; btn.innerHTML='⏳ Starting…';
  statusEl.style.display='block';
  statusEl.className='training-status running';
  statusEl.innerHTML='🚀 Training started…';

  try {
    await fetch(`${API}/api/ml/retrain`,{method:'POST'});
    _retrainPoll = setInterval(async () => {
      const s = await fetch(`${API}/api/ml/status`).then(r=>r.json());
      if (s.status === 'running') {
        statusEl.innerHTML=`⚙️ Training in progress…`;
      } else if (s.status === 'done') {
        clearInterval(_retrainPoll);
        statusEl.className='training-status done';
        const r = s.result;
        statusEl.innerHTML=`✅ Training complete — ROC-AUC: <b>${r.roc_auc}</b> | F1: <b>${r.f1}</b>`;
        btn.disabled=false; btn.innerHTML=`<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0114.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0020.49 15"/></svg> Retrain Model`;
        await loadMlInfo();
        await loadMlHistory();
      } else if (s.status === 'error') {
        clearInterval(_retrainPoll);
        statusEl.className='training-status error';
        statusEl.innerHTML=`❌ Error: ${s.result?.error||'Unknown'}`;
        btn.disabled=false;
      }
    }, 2000);
  } catch(e) {
    statusEl.className='training-status error';
    statusEl.innerHTML=`❌ ${e.message}`;
    btn.disabled=false;
  }
}

async function runPredict() {
  const el = document.getElementById('predict-result');
  el.style.display='none';
  const payload = {
    transaction_amount:           parseFloat(document.getElementById('p-amount').value)||0,
    transaction_type:             document.getElementById('p-tx-type').value,
    account_balance:              parseFloat(document.getElementById('p-balance').value)||0,
    device_type:                  document.getElementById('p-device').value,
    location:                     document.getElementById('p-location').value,
    merchant_category:            document.getElementById('p-category').value,
    card_type:                    document.getElementById('p-card').value,
    authentication_method:        document.getElementById('p-auth').value,
    risk_score:                   0,
    avg_transaction_amount_7d:    parseFloat(document.getElementById('p-avg7').value)||0,
    daily_transaction_count:      parseInt(document.getElementById('p-daily-cnt').value)||0,
    failed_transaction_count_7d:  parseInt(document.getElementById('p-failed').value)||0,
    card_age:                     parseInt(document.getElementById('p-card-age').value)||0,
    transaction_distance:         parseFloat(document.getElementById('p-distance').value)||0,
    ip_address_flag:              parseInt(document.getElementById('p-ip').value)||0,
    previous_fraudulent_activity: parseInt(document.getElementById('p-prev-fraud').value)||0,
    is_weekend:                   parseInt(document.getElementById('p-weekend').value)||0,
    timestamp:                    new Date().toISOString().slice(0,19).replace('T',' '),
  };
  try {
    const res = await fetch(`${API}/api/ml/predict`,{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload),
    }).then(r=>r.json());

    const pct = Math.round((res.fraud_probability||0)*100);
    const cls = res.risk_level==='HIGH'?'badge-red':res.risk_level==='MEDIUM'?'badge-yellow':'badge-green';
    const barColor = res.risk_level==='HIGH'?'#ff3d57':res.risk_level==='MEDIUM'?'#ffc93c':'#00ff87';

    el.style.display='block';
    el.innerHTML=`
      <div class="predict-result-card ${res.fraud_predicted?'result-fraud':'result-ok'}">
        <div class="result-verdict">
          ${res.fraud_predicted
            ? '<span style="font-size:32px">🚨</span><div style="font-size:18px;font-weight:700;color:var(--red)">FRAUD DETECTED</div>'
            : '<span style="font-size:32px">✅</span><div style="font-size:18px;font-weight:700;color:var(--green)">LEGITIMATE</div>'}
        </div>
        <div style="margin:16px 0">
          <div style="display:flex;justify-content:space-between;margin-bottom:6px">
            <span style="color:var(--text2);font-size:12px">Fraud Probability</span>
            <span style="font-weight:700">${pct}%</span>
          </div>
          <div style="height:8px;background:var(--bg3);border-radius:4px;overflow:hidden">
            <div style="height:100%;width:${pct}%;background:${barColor};border-radius:4px;transition:width .5s"></div>
          </div>
        </div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          <span>Risk Level: <span class="badge ${cls}">${res.risk_level}</span></span>
          <span style="color:var(--text3);font-size:11px">Model v${res.model_version}</span>
        </div>
      </div>`;
  } catch(e) {
    el.style.display='block';
    el.innerHTML=`<div style="color:var(--red);padding:16px">❌ ${e.message === 'Failed to fetch' ? 'API not reachable' : e.message}</div>`;
  }
}

async function loadMlHistory() {
  try {
    const rows = await fetch(`${API}/api/ml/history`).then(r=>r.json());
    const el = document.getElementById('ml-history-table');
    if (!rows.length) { el.innerHTML=`<div class="empty-state"><p>No models trained yet</p></div>`; return; }
    el.innerHTML=`
      <table class="mini-table">
        <thead><tr><th>Version</th><th>Algorithm</th><th>ROC-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>Train Size</th><th>Trained At</th><th>Active</th></tr></thead>
        <tbody>${rows.map(r=>`
          <tr>
            <td><code style="font-size:11px">${r.version}</code></td>
            <td>${r.algorithm||'—'}</td>
            <td><span style="color:var(--green);font-weight:600">${r.roc_auc||'—'}</span></td>
            <td>${r.f1_score||'—'}</td>
            <td>${r.precision_score||'—'}</td>
            <td>${r.recall_score||'—'}</td>
            <td>${fmtNum(r.n_train)}</td>
            <td style="color:var(--text3);font-size:11px">${fmtDate(r.trained_at)}</td>
            <td>${r.is_active?'<span class="badge badge-green">active</span>':'<span class="badge badge-gray">—</span>'}</td>
          </tr>`).join('')}
        </tbody>
      </table>`;
  } catch {}
}

// ── Charts ────────────────────────────────────────────────────
const PALETTE=['#4f8ef7','#00ff87','#ffc93c','#ff6b9d','#a78bfa','#34d399','#f97316','#60a5fa','#e879f9','#22d3ee'];

const CHART_DEFAULTS = {
  responsive:true,
  plugins:{
    legend:{labels:{color:'#8899aa',font:{family:'JetBrains Mono',size:11},boxWidth:12}},
    tooltip:{
      backgroundColor:'#161b24',titleColor:'#e2e8f0',bodyColor:'#8899aa',
      borderColor:'#1e2735',borderWidth:1,
      titleFont:{family:'JetBrains Mono'},bodyFont:{family:'JetBrains Mono'},
      callbacks:{
        label: ctx => {
          const ds=ctx.chart.data.datasets[ctx.datasetIndex];
          const val=ctx.parsed.y??ctx.parsed;
          if (ds.label?.includes('%')) return ` ${ds.label}: ${val}%`;
          return ` ${ds.label||''}: ${Number(val).toLocaleString('en-US')}`;
        }
      }
    }
  },
  scales:{
    x:{ticks:{color:'#4a5568',font:{family:'JetBrains Mono',size:10}},grid:{color:'#1e273520'}},
    y:{ticks:{color:'#4a5568',font:{family:'JetBrains Mono',size:10}},grid:{color:'#1e2735'}},
  }
};

function renderChart(id, type, labels, datasets, extra={}) {
  const ctx = document.getElementById(id); if (!ctx) return;
  if (charts[id]) charts[id].destroy();
  const opts = JSON.parse(JSON.stringify(CHART_DEFAULTS));
  if (type==='doughnut'||type==='pie') {
    delete opts.scales;
    opts.plugins.tooltip.callbacks.label = ctx => {
      const total=ctx.chart.data.datasets[0].data.reduce((a,b)=>a+b,0);
      const pct=total>0?((ctx.parsed/total)*100).toFixed(1):0;
      return ` ${ctx.label?.split(' (')[0]||''}: ${Number(ctx.parsed).toLocaleString('en-US')} (${pct}%)`;
    };
  }
  if (extra.indexAxis==='y') opts.indexAxis='y';
  if (extra.dualAxis) {
    opts.scales.y2={
      type:'linear', position:'right',
      ticks:{color:'#ffc93c',font:{family:'JetBrains Mono',size:10},callback:v=>v+'%'},
      grid:{drawOnChartArea:false},
    };
  }
  charts[id]=new Chart(ctx,{type,data:{labels,datasets},options:opts});
}

// ── Init ──────────────────────────────────────────────────────
async function init() {
  await checkApiStatus();
  await loadFilterOptions();
  loadEtlLogs();
}
init();
setInterval(checkApiStatus, 30000);