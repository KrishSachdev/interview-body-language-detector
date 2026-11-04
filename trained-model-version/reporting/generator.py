import datetime

def generate_report_html(eye_log, head_log, shoulder_log, hand_log, duration):
    total = len(eye_log) if len(eye_log) > 0 else 1
    
    eye_pct = (sum(eye_log) / total) * 100
    head_pct = (sum(head_log) / total) * 100
    shoulder_pct = (sum(shoulder_log) / total) * 100
    hand_pct = (sum(hand_log) / total) * 100
    
    html = f"""<div style="padding: 25px; background-color: #f7f9fc; border-radius: 12px; color: #1a1a2e; border: 1px solid #e2e8f0; margin-bottom: 25px;">
<h2 style="color: #0f3460; border-bottom: 2px solid #e94560; padding-bottom: 10px; margin-top: 0;">Performance Breakdown</h2>
<p style="font-size: 1.1em; color: #535c68;"><b>Duration:</b> {duration:.1f}s | <b>Frames:</b> {total} | <b>Time:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<div style="display: flex; flex-direction: column; gap: 15px; margin-top: 25px;">
<div style="font-size: 1.25em; padding: 18px; border-radius: 8px; border-left: 6px solid {'#2ecc71' if eye_pct >= 70 else '#e74c3c'}; background: #fff; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
<strong>Eye Contact Engagement:</strong> <span style="font-size: 1.2em; font-weight: 800; color: {'#2ecc71' if eye_pct >= 70 else '#e74c3c'};">{eye_pct:.1f}%</span>
</div>
<div style="font-size: 1.25em; padding: 18px; border-radius: 8px; border-left: 6px solid {'#2ecc71' if head_pct >= 70 else '#e74c3c'}; background: #fff; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
<strong>Head Position (Upright/Stable):</strong> <span style="font-size: 1.2em; font-weight: 800; color: {'#2ecc71' if head_pct >= 70 else '#e74c3c'};">{head_pct:.1f}%</span>
</div>
<div style="font-size: 1.25em; padding: 18px; border-radius: 8px; border-left: 6px solid {'#2ecc71' if shoulder_pct >= 70 else '#e74c3c'}; background: #fff; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
<strong>Shoulder Alignment:</strong> <span style="font-size: 1.2em; font-weight: 800; color: {'#2ecc71' if shoulder_pct >= 70 else '#e74c3c'};">{shoulder_pct:.1f}%</span>
</div>
<div style="font-size: 1.25em; padding: 18px; border-radius: 8px; border-left: 6px solid {'#2ecc71' if hand_pct >= 60 else '#e74c3c'}; background: #fff; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
<strong>Hand Stability (Avoiding Fidgeting):</strong> <span style="font-size: 1.2em; font-weight: 800; color: {'#2ecc71' if hand_pct >= 60 else '#e74c3c'};">{hand_pct:.1f}%</span>
</div>
</div>
</div>"""
    return html

def save_report(html_content, path="Interview_Performance_Report.html"):
    try:
        with open(path, "w") as f:
            f.write(html_content)
    except:
        pass
    return path
