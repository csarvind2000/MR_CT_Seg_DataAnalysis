import subprocess
from pathlib import Path
from tqdm import tqdm
import SimpleITK as sitk
import pydicom

# ------------------------------
#  Anonymization
# ------------------------------
def anonymize_dicom_dir(in_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in in_dir.glob("*.dcm"):
        try:
            ds = pydicom.dcmread(str(f))
            # remove PHI fields (extend if needed)
            for tag in ["PatientName", "PatientID", "PatientBirthDate",
                        "PatientSex", "OtherPatientIDs", "OtherPatientNames"]:
                if tag in ds:
                    ds.data_element(tag).value = "ANONYMIZED"
            out_file = out_dir / f.name
            ds.save_as(str(out_file))
        except Exception as e:
            print(f"[WARN] Skipped {f}: {e}")

# ------------------------------
#  DICOM → NIfTI
# ------------------------------
def run_dcm2niix(in_dir: Path, out_dir: Path, name_prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = f"{name_prefix}_%p_S%2s"
    cmd = [
        "dcm2niix",
        "-z","y",   # gzip NIfTI
        "-b","y",   # write JSON
        "-f", fmt,
        "-o", str(out_dir),
        str(in_dir)
    ]
    subprocess.run(cmd, check=True)

# ------------------------------
#  N4 Bias Correction
# ------------------------------
def _n4_single(img, shrink, bspline):
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    img_f = sitk.Cast(img, sitk.sitkFloat32)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50,50,30,20])
    corrector.SetShrinkFactor(shrink)
    corrector.SetBSplineGridSpacing(bspline)
    corrected = corrector.Execute(img_f, mask)
    return sitk.Cast(corrected, img.GetPixelID())

def n4_correct(in_nii: Path, out_nii: Path, shrink=2, bspline=(200,)):
    img = sitk.ReadImage(str(in_nii))
    if img.GetDimension() == 4:  # handle 4D
        corrected_vols = []
        size = list(img.GetSize())
        for t in range(size[3]):
            vol = img[:,:,:,t]
            corrected_vols.append(_n4_single(vol, shrink, bspline))
        corrected = sitk.JoinSeries(corrected_vols)
        corrected.CopyInformation(img)
    else:
        corrected = _n4_single(img, shrink, bspline)
        corrected.CopyInformation(img)
    sitk.WriteImage(corrected, str(out_nii), True)

# ------------------------------
#  Main pipeline
# ------------------------------
def dicom_pipeline(input_root: str, output_root: str, do_anonymize=True):
    in_root = Path(input_root).expanduser().resolve()
    out_root = Path(output_root).expanduser().resolve()
    raw_root = out_root / "rawnifti"
    corr_root = out_root / "biascorrectednifti"
    anon_root = out_root / "anonymized"
    raw_root.mkdir(parents=True, exist_ok=True)
    corr_root.mkdir(parents=True, exist_ok=True)
    if do_anonymize:
        anon_root.mkdir(parents=True, exist_ok=True)

    # Loop over study subfolders
    study_dirs = [d for d in in_root.iterdir() if d.is_dir()]

    for d in tqdm(study_dirs, desc="Processing studies"):
        study_name = d.name

        # Step 1: Anonymize (optional)
        dicom_in = d
        if do_anonymize:
            dicom_anon = anon_root / study_name
            dicom_anon.mkdir(parents=True, exist_ok=True)
            anonymize_dicom_dir(d, dicom_anon)
            dicom_in = dicom_anon

        # Step 2: DICOM → NIfTI
        raw_out = raw_root / study_name
        try:
            run_dcm2niix(dicom_in, raw_out, study_name)
        except subprocess.CalledProcessError as e:
            print(f"[WARN] dcm2niix failed for {d}: {e}")
            continue

        # Step 3: MR → N4, CT → skip
        # detect modality from one DICOM file
        modality = None
        for f in dicom_in.glob("*.dcm"):
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                modality = getattr(ds, "Modality", None)
                break
            except Exception:
                continue

        nii_files = list(raw_out.rglob("*.nii")) + list(raw_out.rglob("*.nii.gz"))

        if modality == "MR":
            for nii in tqdm(nii_files, desc=f"N4 bias correction ({study_name})"):
                rel = nii.relative_to(raw_root)
                out_nii = (corr_root / rel).with_suffix(".nii.gz")
                out_nii.parent.mkdir(parents=True, exist_ok=True)
                try:
                    n4_correct(nii, out_nii)
                except Exception as e:
                    print(f"[WARN] N4 failed for {nii}: {e}")
        else:
            # just copy raw nifti to biascorrectednifti for CT
            for nii in nii_files:
                rel = nii.relative_to(raw_root)
                out_nii = (corr_root / rel).with_suffix(".nii.gz")
                out_nii.parent.mkdir(parents=True, exist_ok=True)
                out_nii.write_bytes(nii.read_bytes())

    print("\n✅ Pipeline finished.")
    if do_anonymize: print(f"Anonymized DICOM: {anon_root}")
    print(f"Raw NIfTI:        {raw_root}")
    print(f"Final NIfTI:      {corr_root}")


dicom_pipeline(
    input_root="/data/datasets/TTSH_Thigh_US_Project_20250826/",
    output_root="/data/work/TTSH_US_Thigh/dicom_nifti/nifti_20250908",
    do_anonymize=True
)
