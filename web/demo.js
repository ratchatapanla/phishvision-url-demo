const byId = id => document.getElementById(id);
const input = byId('url');
const button = byId('submit');
const status = byId('status');
const result = byId('result');
const percent = value => (value * 100).toFixed(2) + '%';
const imageMode = new URLSearchParams(window.location.search).get('mode') === 'screenshot';
const file = byId('screenshot');
const imageSubmit = byId('screenshot-submit');
const imageLimit = 8 * 1024 * 1024;
let previewUrl;

function showStatus(text) {
  result.hidden = true;
  status.hidden = false;
  status.textContent = text;
}

function renderResult(data) {
  const phishing = data.prediction === 'Phishing';
  byId('prediction').textContent = data.prediction;
  byId('prediction').classList.toggle('danger', phishing);
  byId('score').textContent = percent(data.phishing_score);
  byId('risk').value = data.phishing_score;
  byId('risk').classList.toggle('danger-meter', phishing);
  status.hidden = true;
  result.hidden = false;
}

async function requestJson(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '');
  return data;
}

byId(imageMode ? 'screenshot-mode' : 'url-mode').setAttribute('aria-current', 'page');
if (imageMode) {
  byId('form').hidden = byId('url-features').hidden = true;
  byId('screenshot-form').hidden = byId('image-size').hidden = false;
  byId('input-heading').textContent = 'อัปโหลดภาพหน้าจอ';
  byId('model-description').textContent = 'คัดกรองภาพหน้าจอเว็บไซต์ด้วย ResNet18';
  byId('scope-note').textContent = 'คัดกรองจากภาพที่อัปโหลด ระบบไม่เปิดเว็บไซต์และไม่บันทึกภาพลงดิสก์';
  showStatus('เลือกภาพแล้วกดวิเคราะห์');
}

requestJson(imageMode ? '/api/screenshot/metrics' : '/api/metrics').then(data => {
  for (const key of ['accuracy', 'recall', 'f1']) byId(key).textContent = percent(data[key]);
  byId('test-count').textContent = 'ผลประเมินโมเดลบนชุด Test ' +
    data.split_counts.test.toLocaleString('en-US') + (imageMode ? ' ภาพ' : ' URL');
  imageSubmit.disabled = false;
}).catch(error => {
  byId('test-count').textContent = 'โหลดผลประเมินโมเดลไม่สำเร็จ';
  if (imageMode) showStatus(error.message || 'เปิดโมเดลภาพไม่สำเร็จ');
});

input.addEventListener('input', () => showStatus('กดวิเคราะห์เพื่อดูผลสำหรับ URL นี้'));
byId('form').addEventListener('submit', async event => {
  event.preventDefault();
  input.readOnly = true;
  button.disabled = true;
  showStatus('กำลังวิเคราะห์ URL…');
  try {
    const data = await requestJson('/api/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({url: input.value}),
    });
    for (const key of ['url_length', 'path_segments', 'entropy']) byId(key).textContent = data[key];
    renderResult(data);
  } catch (error) {
    showStatus(error.message || 'วิเคราะห์ไม่สำเร็จ กรุณาลองอีกครั้ง');
  } finally {
    input.readOnly = false;
    button.disabled = false;
  }
});

file.addEventListener('change', () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const preview = byId('preview');
  preview.hidden = true;
  preview.removeAttribute('src');
  const selected = file.files[0];
  if (!selected) return showStatus('เลือกภาพแล้วกดวิเคราะห์');
  if (selected.size > imageLimit) return showStatus('ไฟล์ภาพต้องมีขนาดไม่เกิน 8 MB');
  previewUrl = URL.createObjectURL(selected);
  preview.src = previewUrl;
  preview.hidden = false;
  showStatus('กดวิเคราะห์เพื่อดูผลของภาพนี้');
});
byId('screenshot-form').addEventListener('submit', async event => {
  event.preventDefault();
  const selected = file.files[0];
  if (!selected || selected.size > imageLimit) return;
  file.disabled = imageSubmit.disabled = true;
  showStatus('กำลังวิเคราะห์ภาพ…');
  try {
    const data = await requestJson('/api/screenshot', {method: 'POST', body: selected});
    byId('image-size').textContent = 'ขนาดภาพ ' + data.width + ' × ' + data.height + ' พิกเซล';
    renderResult(data);
  } catch (error) {
    showStatus(error.message || 'วิเคราะห์ภาพไม่สำเร็จ กรุณาลองอีกครั้ง');
  } finally {
    file.disabled = imageSubmit.disabled = false;
  }
});
