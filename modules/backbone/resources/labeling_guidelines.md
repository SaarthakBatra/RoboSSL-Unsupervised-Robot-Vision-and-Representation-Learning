# TUM RGB-D Manual Labeling Guidelines

This document provides a detailed, atomic checklist for reviewing and confirming pseudo-labels during the manual review phase (`01b_label_review.ipynb`).

> [!IMPORTANT]
> **Priority Rule:** Evaluate **Class 4 (Far-Field)** first. If the camera is far away, it is automatically Class 4, regardless of how blurry or sharp it is. Only evaluate Classes 0-3 if the frame is a standard/close-up view.

---

## 🟢 Class 0: Sharp & Stationary
*These are high-quality, static shots. The camera is stable and the focus is locked.*

- [ ] **Distance:** The frame is a standard or close-up view of the desk (NOT a wide room shot).
- [ ] **Sharpness:** Textures on the desk (paper, keyboard, objects) are crisp and well-defined.
- [ ] **Edges:** Object boundaries are hard and distinct; no "glowing" or smearing.
- [ ] **Motion:** There is zero visible motion blur or streaking anywhere in the frame.

---

## 🟡 Class 1: Sharp & Moving
*The camera is actively moving (panning), but the image remains in focus.*

- [ ] **Distance:** Standard or close-up view of the desk.
- [ ] **Sharpness:** The primary subjects in the center of the frame are in focus.
- [ ] **Motion Context:** The composition feels like mid-transition (objects entering/leaving the frame).
- [ ] **Edge Artifacts:** You may see very minor directional streaking on the extreme outer edges of the frame due to movement, but the center is sharp.

---

## 🟠 Class 2: Mild Blur
*The image has degraded quality due to a slight bump, fast movement, or autofocus hunting, but is still usable.*

- [ ] **Distance:** Standard or close-up view of the desk.
- [ ] **Soft Edges:** Object boundaries (like the edge of a monitor or piece of paper) appear soft, smeared, or slightly doubled.
- [ ] **Detail Loss:** Fine text or small textures are illegible or muddy.
- [ ] **Object Identity:** Despite the blur, you can still easily and immediately identify all major objects on the desk.

---

## 🔴 Class 3: High Blur
*These are severe failure cases caused by fast whip-pans or total focus failure.*

- [ ] **Distance:** Standard or close-up view of the desk.
- [ ] **Severe Distortion:** The image is dominated by heavy directional streaking (motion blur) or extreme out-of-focus bokeh.
- [ ] **Total Detail Loss:** Almost all texture and fine detail is obliterated.
- [ ] **Object Obscurity:** It is difficult to identify smaller objects on the desk without looking at adjacent, sharper frames for context.

---

## 🔵 Class 4: Far-Field Viewpoints
*The camera has moved significantly away from the starting position to capture the wider environment.*

- [ ] **Distance:** The camera is physically pulled back from the main desk area.
- [ ] **Environment Context:** You can see a wide view of the room (e.g., walls, floor, other furniture, ceiling).
- [ ] **Override:** This overrides all other classes. Even if the frame is highly blurry or perfectly sharp, if it is a far-field shot, it must be Class 4.

---

## 📝 Optional Metadata Tracking (For Future Use)
*Since the Global Orchestrator will handle the spec update if these are officially added, you can simply make notes of these conditions during your current review if desired.*

### Quality Check
- [ ] **Overexposed:** Image is blown out or purely white in areas (loss of detail due to brightness).
- [ ] **Underexposed:** Image is too dark to clearly make out features in the shadows.

### Depth Check
- [ ] **Shallow Depth of Field:** The foreground is sharp, but the background is heavily blurred out (macrostyling).

### Color / Lighting Check
- [ ] **Color Cast:** The image has an unusually strong color tint (e.g., heavily yellow/orange from a desk lamp) compared to standard room lighting.
