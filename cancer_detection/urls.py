from django.urls import path, include

urlpatterns = [
    path("predict_cancer/", include("breast_cancer.urls")),
    path("lung_cancer_detection/", include("lung_cancer.urls")),
    path("", include("home_page.urls")),
]
