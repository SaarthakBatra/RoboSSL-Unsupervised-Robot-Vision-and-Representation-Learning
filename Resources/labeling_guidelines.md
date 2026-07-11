# TUM RGB-D Manual Labeling Guidelines (Motion/Blur)

This document provides a detailed checklist for reviewing and confirming the **Motion/Blur** pseudo-labels during the manual review phase (`01b_label_review.ipynb`).

> [!IMPORTANT]
> **Priority Rule:** The `motion_label` is strictly a measure of **image sharpness and motion blur severity**, evaluated from a robotics feature-tracking perspective (e.g., SIFT, ORB). 
> **Content does not matter.** Whether the camera is focused on the main desk or has moved far away to show walls and chairs, you must grade it *purely* on how blurry or sharp the image is.

---

## 🟢 Class 0: Perfectly Sharp (Golden Standard)
*These are high-quality, static shots. The camera is stable and the focus is locked. This is the ideal frame for robotics visual odometry.*

- [ ] **Sharpness:** Textures anywhere in the frame (paper, keyboard, objects, walls) are crisp and well-defined.
- [ ] **Edges:** Object boundaries are hard and distinct; no "glowing" or smearing.
- [ ] **Motion:** There is zero visible motion blur or streaking anywhere in the frame.

---

## 🟡 Class 1: Very Slight Motion Blur
*The camera is actively moving (e.g., panning), introducing a very tiny amount of blur, but the image remains highly usable for feature tracking.*

- [ ] **Motion Context:** The composition feels like mid-transition, but the camera movement was not overly aggressive.
- [ ] **Edge Artifacts:** You may see very minor directional streaking on the edges of objects, but the majority of the image is still sharp.
- [ ] **Detail:** Fine details might be slightly softened, but nothing is heavily distorted.

---

## 🟠 Class 2: Moderate Blur
*The image has degraded quality due to a bump or fast movement. Edges are softening, but main shapes are clear.*

- [ ] **Soft Edges:** Object boundaries (like the edge of a monitor or piece of paper) appear soft, smeared, or slightly doubled.
- [ ] **Detail Loss:** Fine text or small textures are illegible or muddy.
- [ ] **Object Identity:** Despite the blur, you can still easily identify all major objects and their general geometry. 

---

## 🔴 Class 3: Heavy Blur
*These are severe failure cases caused by fast whip-pans. Feature tracking would struggle immensely here.*

- [ ] **Severe Distortion:** The image is dominated by heavy directional streaking (motion blur).
- [ ] **Total Detail Loss:** Almost all texture and fine detail is obliterated.
- [ ] **Object Obscurity:** It is difficult to identify smaller objects without looking at adjacent, sharper frames for context.

---

## 🔵 Class 4: Completely Blurry / Unusable
*The absolute worst-case scenario. The image is a complete smear and useless for computer vision tasks.*

- [ ] **Unrecognizable:** It is nearly impossible to tell what the camera is looking at due to extreme motion blur.
- [ ] **Ghosting/Warping:** Severe doubling or tearing of the image across the entire frame.

---

## 📝 Note on Depth and Exposure
You do **not** need to manually review Depth or Exposure. These are now fully automated based on physical depth sensors and RGB math! Just focus your manual review entirely on the 0-4 Blur scale above.
