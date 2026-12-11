const form = document.getElementById('prediction-form');
  const button = document.getElementById('predict-button');
  const errorBox = document.getElementById('error');
  const result = document.getElementById('result');
  const metricsHost = document.getElementById('metrics');
  const metricLabels = [['accuracy','Accuracy'],['precision','Precision'],['recall','Recall'],['f1_score','F1 score'],['roc_auc','ROC-AUC']];

  async function loadModelInfo() {
    try {
      const response = await fetch('/model-info');
      if (!response.ok) throw new Error('Model performance information is unavailable.');
      const info = await response.json();
      const values = info.evaluation;
      metricsHost.replaceChildren(...metricLabels.map(([key,label]) => {
        const card = document.createElement('article'); card.className = 'card';
        const title = document.createElement('div'); title.className = 'card-label'; title.textContent = label;
        const value = document.createElement('div'); value.className = 'metric'; value.textContent = `${(values[key]*100).toFixed(1)}%`;
        const caption = document.createElement('div'); caption.className = 'metric-status'; caption.textContent = 'Held-out test set';
        card.append(title,value,caption); return card;
      }));
      document.getElementById('model-meta').textContent = `Model ${info.model_version} · ${info.evaluation_sample_count.toLocaleString()} held-out customers · threshold ${(info.decision_threshold*100).toFixed(0)}%`;
    } catch (error) {
      metricsHost.textContent = error.message;
      document.getElementById('model-meta').textContent = 'Unable to load model evaluation';
    }
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    button.disabled = true; button.textContent = 'Assessing…'; errorBox.textContent = '';
    const data = Object.fromEntries(new FormData(form).entries());
    for (const key of ['seniorcitizen','tenure','monthlycharges','totalcharges']) data[key] = Number(data[key]);
    try {
      const response = await fetch('/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
      const payload = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(payload.detail) ? payload.detail.map(item => item.msg).join('; ') : payload.detail;
        throw new Error(detail || 'Prediction request failed. Check the customer information and try again.');
      }
      const percent = payload.churn_probability * 100;
      const isHigh = payload.prediction === 1;
      document.getElementById('probability').textContent = `${percent.toFixed(1)}%`;
      const fill = document.getElementById('probability-fill'); fill.style.width = `${percent}%`; fill.className = `fill ${isHigh ? '' : 'safe'}`;
      const meter = document.querySelector('[role="meter"]'); meter.setAttribute('aria-valuenow', percent.toFixed(1));
      document.getElementById('classification').textContent = `Classification: ${payload.churn_label} · Decision threshold ${(payload.decision_threshold*100).toFixed(0)}%`;
      const badge = document.getElementById('risk-badge'); badge.textContent = `${payload.risk_classification} churn risk`; badge.className = `badge ${isHigh ? 'high' : 'low'}`;
      const recommendation = document.getElementById('recommendation'); recommendation.className = `recommendation ${isHigh ? '' : 'safe'}`;
      document.getElementById('recommendation-title').textContent = payload.recommended_retention_action;
      const actions = document.getElementById('actions'); actions.replaceChildren(...payload.suggested_actions.map(text => {const li=document.createElement('li');li.textContent=text;return li;}));
      document.getElementById('disclaimer').textContent = payload.marketing_notice;
      result.classList.add('visible'); result.scrollIntoView({behavior:'smooth',block:'nearest'});
    } catch (error) { errorBox.textContent = error.message || 'Unable to complete prediction. Please try again.'; }
    finally { button.disabled = false; button.textContent = 'Assess churn risk'; }
  });
  loadModelInfo();
