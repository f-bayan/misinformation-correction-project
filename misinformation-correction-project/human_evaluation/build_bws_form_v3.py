import json, random, html as htmllib

random.seed(99)

with open("/sessions/beautiful-nifty-shannon/mnt/uploads/bws_annotation_items.json") as f:
    items = json.load(f)

models = ["qwen2.5-3b", "llama3.1-8b", "qwen2.5-7b", "mistral-7b"]
labels = ["A", "B", "C", "D"]

shuffled = []
for item in items:
    order = models[:]
    random.shuffle(order)
    shuffled.append(order)

model_order = [{"claim_id": items[i]["claim_id"], "order": shuffled[i]} for i in range(len(items))]
with open("/sessions/beautiful-nifty-shannon/mnt/outputs/model_order.json", "w") as f:
    json.dump(model_order, f, indent=2)

js_items = []
for i, item in enumerate(items):
    order = shuffled[i]
    js_items.append({
        "claim_id": item["claim_id"],
        "dataset": item["dataset"],
        "strategy": item["strategy"],
        "label_to_model": {labels[j]: order[j] for j in range(4)}
    })

questions_html = ""
for i, item in enumerate(items):
    order = shuffled[i]
    strat_label = "Alternative Explanation" if item["strategy"] == "AE" else "Truth Sandwich"
    ds_label = "PubHealth" if item["dataset"] == "pubhealth" else "ClimateFever"

    corrections_html = ""
    for j, model in enumerate(order):
        lbl = labels[j]
        text = htmllib.escape(item["corrections"][model])
        corrections_html += f"""
        <div class="correction">
          <div class="correction-label">Correction {lbl}</div>
          <div class="correction-text">{text}</div>
        </div>"""

    questions_html += f"""
    <div class="item" id="item-{i+1}">
      <div class="item-header">
        <span class="item-num">Item {i+1} of 20</span>
        <span class="item-meta">{ds_label} &middot; {strat_label}</span>
      </div>
      <div class="claim-box">
        <span class="claim-label">FALSE CLAIM:</span>
        <span class="claim-text">{htmllib.escape(item["claim"])}</span>
      </div>
      <p class="instruction-sub">Four AI models each wrote a correction for this false claim. Read all four, then answer below.</p>
      {corrections_html}
      <div class="error-banner" id="err-{i}" style="display:none; background:#fee2e2; border:1px solid #f87171; border-radius:6px; padding:10px 14px; margin-top:10px; color:#b91c1c; font-size:0.9em;"></div>
      <div class="radio-group">
        <div class="radio-row">
          <span class="radio-label">Which correction is the <strong>BEST</strong>?</span>
          {"".join(f'<label><input type="radio" name="best_{i}" value="{lbl}"> {lbl}</label>' for lbl in labels)}
        </div>
        <div class="radio-row">
          <span class="radio-label">Which correction is the <strong>WORST</strong>?</span>
          {"".join(f'<label><input type="radio" name="worst_{i}" value="{lbl}"> {lbl}</label>' for lbl in labels)}
        </div>
      </div>
    </div>"""

js_items_json = json.dumps(js_items)

SCRIPT_URL = "https://script.google.com/macros/s/AKfycbxFqiITbqzzD-VIH4tBJGb7SkVFW_cSiK3OiMQuMmpyy1nayMsZFoSbv0ztUYnrDSDb/exec"

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Correction Quality Evaluation</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 860px; margin: 0 auto; padding: 20px 24px 60px; background: #f9f9f9; color: #222; }}
  h1 {{ font-size: 1.5em; margin-bottom: 4px; }}
  .intro {{ background: #fff; border-left: 4px solid #2563eb; padding: 16px 20px; margin-bottom: 32px; border-radius: 4px; font-size: 0.95em; line-height: 1.6; }}
  .intro b {{ color: #2563eb; }}
  .item {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 20px 24px; margin-bottom: 28px; }}
  .item-header {{ display: flex; justify-content: space-between; margin-bottom: 12px; font-size: 0.85em; color: #666; }}
  .item-num {{ font-weight: bold; color: #333; }}
  .claim-box {{ background: #fef3c7; border: 1px solid #f59e0b; border-radius: 6px; padding: 12px 16px; margin-bottom: 14px; }}
  .claim-label {{ font-weight: bold; color: #b45309; margin-right: 8px; font-size: 0.85em; text-transform: uppercase; }}
  .claim-text {{ font-style: italic; }}
  .instruction-sub {{ font-size: 0.88em; color: #555; margin: 0 0 14px; }}
  .correction {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 12px 16px; margin-bottom: 10px; background: #fafafa; }}
  .correction-label {{ font-weight: bold; font-size: 0.9em; color: #2563eb; margin-bottom: 6px; }}
  .correction-text {{ font-size: 0.93em; line-height: 1.6; }}
  .radio-group {{ background: #f0f4ff; border-radius: 6px; padding: 14px 18px; margin-top: 14px; }}
  .radio-row {{ display: flex; align-items: center; gap: 18px; margin-bottom: 8px; flex-wrap: wrap; }}
  .radio-row:last-child {{ margin-bottom: 0; }}
  .radio-label {{ font-size: 0.92em; min-width: 280px; }}
  .radio-row label {{ font-size: 0.92em; display: flex; align-items: center; gap: 5px; cursor: pointer; }}
  .annotator-field {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 16px 24px; margin-bottom: 24px; }}
  .annotator-field label {{ font-weight: bold; display: block; margin-bottom: 6px; }}
  .annotator-field input {{ width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 4px; font-size: 0.95em; box-sizing: border-box; }}
  .submit-btn {{ display: block; background: #2563eb; color: white; border: none; padding: 14px 36px; font-size: 1.05em; border-radius: 6px; cursor: pointer; margin: 32px auto 0; }}
  .submit-btn:hover {{ background: #1d4ed8; }}
  .submit-btn:disabled {{ background: #93c5fd; cursor: not-allowed; }}
  #top-error {{ display:none; background:#fee2e2; border:1px solid #f87171; border-radius:8px; padding:14px 18px; margin-bottom:20px; color:#b91c1c; font-weight:bold; }}
  #result {{ display: none; background: #d1fae5; border: 1px solid #34d399; border-radius: 8px; padding: 20px; margin-top: 24px; }}
  #result h3 {{ margin-top: 0; }}
  #submit-error {{ display:none; background:#fee2e2; border:1px solid #f87171; border-radius:8px; padding:20px; margin-top:24px; }}
  #submit-error h3 {{ margin-top:0; color:#b91c1c; }}
  .copy-btn {{ background: #059669; color: white; border: none; padding: 8px 20px; border-radius: 4px; cursor: pointer; font-size: 0.9em; margin-top: 8px; }}
</style>
</head>
<body>
<h1>Correction Quality Evaluation</h1>

<div id="top-error"></div>

<div class="intro">
  <p><b>Thank you for helping with this research!</b> This evaluation is part of a thesis on AI-generated fact-checking corrections.</p>
  <p>You will see <b>20 false claims</b>. For each claim, four AI models wrote a correction. Read the false claim and all four corrections (A, B, C, D), then select the <b>best</b> correction (the one that most clearly and accurately corrects the false claim) and the <b>worst</b> correction (the one that does the poorest job).</p>
  <p>There are no right or wrong answers. We want your honest opinion. Takes about <b>20&ndash;30 minutes</b>. All responses are anonymous.</p>
</div>

<form id="bws-form">
  <div class="annotator-field">
    <label for="annotator_id">Your name or nickname (stays private, used only to track responses):</label>
    <input type="text" id="annotator_id" name="annotator_id" placeholder="e.g. Anna">
  </div>

  {questions_html}

  <button type="button" class="submit-btn" onclick="handleSubmit()">Submit My Answers</button>
</form>

<div id="result">
  <h3>&#10003; Thank you! Your responses have been submitted.</h3>
  <p>Your answers have been saved automatically. You can close this page.</p>
  <p style="font-size:0.85em; color:#555;">If you think something went wrong, use the backup button below:</p>
  <button class="copy-btn" onclick="downloadCSV()">&#8595; Download CSV (backup)</button>
</div>

<div id="submit-error">
  <h3>&#9888; Submission failed</h3>
  <p>Please use the backup button to download your answers and email the file to <b>farzanebayan@gmail.com</b>.</p>
  <button class="copy-btn" onclick="downloadCSV()">&#8595; Download CSV</button>
</div>

<script>
const SCRIPT_URL = "{SCRIPT_URL}";
let csvOutput = "";

const ITEMS = {js_items_json};

function showError(elementId, message) {{
  const el = document.getElementById(elementId);
  el.textContent = message;
  el.style.display = "block";
  el.scrollIntoView({{ behavior: "smooth", block: "center" }});
}}

function clearErrors() {{
  document.getElementById("top-error").style.display = "none";
  for (let i = 0; i < 20; i++) {{
    const el = document.getElementById("err-" + i);
    if (el) {{ el.style.display = "none"; el.textContent = ""; }}
  }}
}}

function handleSubmit() {{
  clearErrors();

  const annotator = document.getElementById("annotator_id").value.trim();
  if (!annotator) {{
    showError("top-error", "Please enter your name before submitting.");
    document.getElementById("annotator_id").focus();
    return;
  }}

  for (let i = 0; i < 20; i++) {{
    const bestInputs = document.querySelectorAll('input[name="best_' + i + '"]');
    const worstInputs = document.querySelectorAll('input[name="worst_' + i + '"]');
    const best = [...bestInputs].find(r => r.checked)?.value || null;
    const worst = [...worstInputs].find(r => r.checked)?.value || null;
    if (!best || !worst) {{
      showError("err-" + i, "Please select both a Best and a Worst correction for item " + (i+1) + ".");
      return;
    }}
    if (best === worst) {{
      showError("err-" + i, "Best and Worst cannot be the same correction for item " + (i+1) + ".");
      return;
    }}
  }}

  // Build CSV rows
  const csvRows = ["annotator,claim_id,dataset,strategy,Item1,Item2,Item3,Item4,BestItem,WorstItem"];
  for (let i = 0; i < 20; i++) {{
    const item = ITEMS[i];
    const bestInputs = document.querySelectorAll('input[name="best_' + i + '"]');
    const worstInputs = document.querySelectorAll('input[name="worst_' + i + '"]');
    const bestLabel = [...bestInputs].find(r => r.checked)?.value || "";
    const worstLabel = [...worstInputs].find(r => r.checked)?.value || "";
    const bestModel = item.label_to_model[bestLabel] || "";
    const worstModel = item.label_to_model[worstLabel] || "";
    const order = ["A","B","C","D"].map(l => item.label_to_model[l]);
    csvRows.push([annotator, item.claim_id, item.dataset, item.strategy,
                  order[0], order[1], order[2], order[3],
                  bestModel, worstModel].join(","));
  }}

  csvOutput = csvRows.join("\\n");

  const btn = document.querySelector(".submit-btn");
  btn.textContent = "Submitting...";
  btn.disabled = true;

  fetch(SCRIPT_URL, {{
    method: "POST",
    mode: "no-cors",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify(csvRows.slice(1).map(r => r.split(",")))
  }}).then(() => {{
    document.getElementById("result").style.display = "block";
    document.getElementById("result").scrollIntoView({{ behavior: "smooth" }});
  }}).catch(() => {{
    document.getElementById("submit-error").style.display = "block";
    document.getElementById("submit-error").scrollIntoView({{ behavior: "smooth" }});
    btn.textContent = "Submit My Answers";
    btn.disabled = false;
  }});
}}

function downloadCSV() {{
  const blob = new Blob([csvOutput], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "bws_annotation.csv";
  a.click();
}}
</script>
</body>
</html>"""

with open("/sessions/beautiful-nifty-shannon/mnt/outputs/bws_annotation_form.html", "w", encoding="utf-8") as f:
    f.write(html_content)

with open("/sessions/beautiful-nifty-shannon/mnt/Papers/bws_annotation_form.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("Done.")
