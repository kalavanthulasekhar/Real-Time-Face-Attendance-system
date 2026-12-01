# Real-Time Face Attendance System

A desktop application for registering students, training a face-recognition model, and recording attendance to Excel. It is implemented in Python with Tkinter, OpenCV, and a hybrid Local Binary Patterns (LBP) and PCA (Eigenfaces) recognition approach.

**Live app:** [Add live application URL here]()

> **Project status:** This is a local academic/prototype application. Face recognition can make mistakes and should not be treated as the sole authority for attendance or identity decisions.

## Features

- Dashboard-style interface that groups enrollment, training, attendance, and record tools.
- Capture student face samples from a webcam.
- Train an LBP/PCA model from the local image dataset.
- Record attendance from a live webcam session.
- Recognize a face in a selected image.
- View registered students and subject attendance sheets.
- Build and export consolidated attendance summaries.
- Run recognition benchmarks and simulated lighting tests.

## How Recognition Works

1. OpenCV's Haar cascade detects a frontal face. The application proceeds only when exactly one face is detected.
2. The face image is resized to 250 × 250 pixels, median-filtered, converted to grayscale, and enhanced with CLAHE.
3. The processor extracts spatial LBP histograms using an 8 × 8 grid, radius 2, and 8 sampling points.
4. It also projects the preprocessed image into a PCA Eigenfaces space.
5. Recognition compares the LBP and PCA rankings and returns a candidate shared by their top-five lists, subject to an LBP distance cutoff.

The current LBP cutoff is 11.0, calibrated against a small held-out split of this dataset. It is intended to reject low-similarity matches rather than force an identity. Revalidate it with representative held-out samples if the camera, lighting, or enrolled dataset changes; stricter rejection can also leave genuine faces unrecognized.

## Project Structure

```text
Face_Attendance_System/
├── app.py                    # Tkinter desktop application
├── processor.py              # Face detection, preprocessing, training, and recognition
├── benchmark.py              # LBP, PCA, and combined-method benchmark
├── illumination_test.py      # Simulated lighting and contrast tests
├── evaluate.py               # Recognition-distance inspection utility
├── requirements.txt          # Python package dependencies
├── registered_students.csv   # Student enrollment register (created/updated by the app)
├── dataset/                  # Captured face images, grouped by student
├── models/                   # Serialized trained model
└── attendance/               # Attendance and exported summary workbooks
```

The application creates the `dataset/` and `attendance/` directories if they are missing. File paths are relative to the current working directory, so launch the app from the project directory.

## Requirements

- Desktop environment with Tkinter support
- Python 3.10 or later
- A webcam for image capture and live attendance

Tkinter is included with most standard Windows Python installations. On other platforms, install or enable Tcl/Tk support if it is not already available.

## Installation

Open PowerShell in the project directory and create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, run the interpreter and pip directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Application

From the project directory:

```powershell
python app.py
```

Or, when using the virtual environment directly:

```powershell
.\.venv\Scripts\python.exe app.py
```

## Typical Workflow

1. **Register a student:** Enter an enrollment ID and name, then select **Take Images**. Keep one frontal face visible; press **Q** in the camera window to cancel capture.
2. **Train the model:** Select **Train Images** after collecting samples. Training requires at least two readable face images in the dataset.
3. **Record attendance:** Select **Automatic Attendance**, enter the subject, and allow the webcam to scan. Press **Q** to finish. A completion dialog reports the number of unique students recognized; camera-stream interruptions are reported separately.
4. **Review records:** Use **Check Sheets** to inspect individual workbooks and the consolidated summary. The summary can be exported to Excel.
5. **Recognize a still image:** Use **Browse & Recognize** to select a face image.

## Data and Output

- Student face samples are stored under `dataset/<enrollment>_<name>/`.
- The trained model is written to `models/trained_model.pkl`.
- Attendance is written to `attendance/<subject>_<YYYY-MM-DD>.xlsx` with enrollment, name, date, and time columns.
- The student register contains enrollment, name, and registration date columns.
- Consolidated summary exports are saved in the `attendance/` directory.

Keep the enrollment ID consistent between registration and attendance. Use simple subject names containing letters, numbers, hyphens, or underscores.

## Research and Test Utilities

Run these scripts from the project directory:

```powershell
python benchmark.py
python illumination_test.py
```

`benchmark.py` compares the methods using a per-student train/test split. Since images may come from the same capture session, its accuracy is only an in-dataset check, not a measure of performance on new sessions. `illumination_test.py` applies simulated brightness and shadow changes; these synthetic results do not guarantee performance under real-world conditions. `evaluate.py` contains a helper for printing nearest LBP and PCA matches for a supplied image path.

## Viva Preparation

Use these answers as a starting point and align any claims about measured accuracy or parameter selection with the results in your report.

### Why use Enhanced LBP with radius R = 2?

LBP represents local texture by comparing a pixel with samples around it. A radius of 2 examines a neighborhood wider than radius 1, which can capture slightly broader facial texture patterns while remaining local. The implementation uses 8 sampling points and computes normalized histograms in spatial blocks to retain coarse location information. R = 2 is the chosen configuration in this project, not a universally optimal value; a claim that it outperforms other radii should be supported by a controlled comparison on the same train/test split.

### How does CLAHE differ from global histogram equalization?

Global histogram equalization uses one intensity distribution for the whole image. CLAHE equalizes small regions independently and clips histogram peaks before redistribution. This can improve local contrast when lighting varies across a face while limiting excessive contrast amplification. It can still alter image texture, so its benefit should be measured on representative data.

### Why compute L = AᵀA for PCA?

Let A be the centered face-data matrix with one image per column. Directly finding eigenvectors of the pixel-space covariance matrix A Aᵀ can be expensive because its dimensions are the number of pixels squared. The dual matrix L = AᵀA is only the number of training images squared. Its non-zero eigenvalues match those of A Aᵀ, and an eigenvector v of L gives a pixel-space eigenface proportional to A v. This is the Eigenfaces computation used here.

### How does Subjective Selection reduce false matches?

The recognizer ranks candidates independently with LBP and PCA, then returns the first student in their shared top-five lists, prioritizing the LBP order. Agreement provides a second check instead of accepting a match from only one ranking. The current LBP distance cutoff is 11.0 in Chi-Square distance units, calibrated against held-out images from this dataset. This is a heuristic, not a calibrated probability or a guarantee against false matches; a genuine face may also be rejected, particularly under different lighting or camera conditions.

### Why does the application require exactly one detected face?

The current attendance flow maps one detected face to one recognition result at a time. Requiring exactly one face avoids ambiguous multi-person frames, but it means group attendance requires students to be scanned individually.

## Live Demonstration Checklist

- Confirm the webcam works and the application starts from the project directory.
- Check that each intended student has clear samples in `dataset/` and an enrollment entry in `registered_students.csv`.
- Retrain the model after adding, removing, or replacing dataset images. The saved model is not updated automatically.
- Run a recognition test and a short attendance test before presenting.
- Back up the `attendance/` directory before the demonstration. It already contains dated workbooks; do not delete or overwrite them unless they are confirmed to be disposable test data.
- Use a distinct demonstration subject name and verify the resulting workbook before exporting a summary.

An automatic attendance reset script is intentionally not included: existing workbook names do not distinguish test data from records that should be kept. Back up the folder and manually remove or move only workbooks that have been confirmed as disposable.

## Privacy and Security

The dataset contains personally identifiable biometric data. Obtain appropriate consent, restrict access to the project directory, and securely remove face images and attendance records when they are no longer needed. Avoid sharing the dataset, model, or reports publicly.

The model file is loaded using Python `pickle`. Only load model files created by a trusted source; loading an untrusted pickle file can execute malicious code.

## Troubleshooting

- **Camera unavailable:** Close other applications using the webcam and check Windows camera permissions.
- **Camera stream interrupted:** Check the webcam connection. Any attendance recorded before the interruption remains saved.
- **No face detected:** Use good, even lighting, face the camera, and ensure only one face is visible.
- **Recognition does not work:** Capture clear samples for each student, then retrain the model.
- **No attendance workbook appears:** Confirm the subject was entered and a recognized face was detected during the session.
- **Missing Python package:** Activate the project virtual environment and reinstall dependencies with `pip install -r requirements.txt`.
