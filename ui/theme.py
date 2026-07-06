def generate_metric_card(title, status_text, is_good):
    # Modern glassmorphism / premium UI cards
    bg_color = "rgba(15, 23, 42, 0.6)"
    border_color = "rgba(255, 255, 255, 0.1)"
    
    if is_good:
        text_color = "#10b981" # Emerald 500
        glow = "0 0 10px rgba(16, 185, 129, 0.2)"
    else:
        text_color = "#ef4444" # Red 500
        glow = "0 0 10px rgba(239, 68, 68, 0.2)"
        
    return f"""
    <div style="background: {bg_color}; backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); 
                border-radius: 12px; padding: 15px 20px; border: 1px solid {border_color}; 
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), {glow}; margin-bottom: 10px;
                display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;">
         <p style="color: #94a3b8; font-size: 0.75rem; font-weight: 600; margin: 0 0 5px 0; letter-spacing: 1px; text-transform: uppercase;">{title}</p>
         <p style="color: {text_color}; font-size: 1.1rem; font-weight: 700; margin: 0; text-shadow: 0 1px 2px rgba(0,0,0,0.3);">{status_text}</p>
    </div>
    """

def get_waiting_overlay(frame):
    import cv2
    # Create a nice darkened, blurred overlay for the waiting state
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
    # Apply darkening
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Wait state text
    text1 = "INTERVIEW SIMULATOR READY"
    text2 = "Click START INTERVIEW in the sidebar"
    
    font = cv2.FONT_HERSHEY_DUPLEX
    
    # Calculate text size for centering
    ts1 = cv2.getTextSize(text1, font, 1.2, 2)[0]
    ts2 = cv2.getTextSize(text2, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)[0]
    
    x1 = (frame.shape[1] - ts1[0]) // 2
    y1 = (frame.shape[0]) // 2 - 20
    
    x2 = (frame.shape[1] - ts2[0]) // 2
    y2 = (frame.shape[0]) // 2 + 40
    
    cv2.putText(frame, text1, (x1, y1), font, 1.2, (255, 255, 255), 2)
    cv2.putText(frame, text2, (x2, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)
    
    return frame
