import os
import tempfile

from django.shortcuts import render

from .utils import predict_image, extract_parameters_from_pdf, make_pdf_prediction

# Example tissue images (BreakHis, 400x) shown on the page so anyone can try it
SAMPLES = [(f"samples/breast/{kind.lower()}_{i}.png", kind)
           for kind in ("Benign", "Malignant") for i in (1, 2, 3)]


def predict_cancer(request):
    """
    Breast cancer page. Takes either a mammogram image (CNN) or a PDF report
    with the 30 Wisconsin dataset measurements (logistic regression).
    """
    result = None
    confidence = None
    error = None
    upload_type = request.POST.get("upload-type", "image")

    if request.method == "POST" and request.FILES.get("file"):
        uploaded_file = request.FILES["file"]
        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        # Save to a temp file, run the model, then delete it. Nothing is kept.
        fd, file_path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                for chunk in uploaded_file.chunks():
                    f.write(chunk)

            if upload_type == "image":
                result, confidence = predict_image(file_path)
            elif upload_type == "pdf":
                extracted_data = extract_parameters_from_pdf(file_path)
                result, confidence = make_pdf_prediction(extracted_data)
            else:
                error = "Please pick either a mammogram image or a PDF report."
        except Exception as e:
            error = str(e)
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    return render(request, "index.html", {
        "result": result,
        "confidence": round(confidence * 100, 1) if confidence is not None else None,
        "error": error,
        "upload_type": upload_type,
        "samples": SAMPLES,
        "active": "breast",
    })
