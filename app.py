
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms


# 1. Original CNN Architecture
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(4 * 4 * 128, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x


# 2. Load Trained Model
@st.cache_resource
def load_model():
    model = CNN()

    model.load_state_dict(
        torch.load("cifar10_model.pth", map_location="cpu")
    )

    model.eval()
    return model


model = load_model()


# 3. CIFAR-10 Classes
classes = [
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


# 4. Image Transformation
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])


# 5. Streamlit Website
st.title("CIFAR-10 Image Classifier 🧠")

st.write("Upload an image and let CNN predict its class!")

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(img, caption="Uploaded Image", width=300)

    if st.button("Predict"):

        image = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(image)
            predicted = output.argmax(1).item()

        st.success(
            f"Prediction: {classes[predicted].upper()}"
        )
