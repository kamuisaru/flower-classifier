import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Настройки страницы
st.set_page_config(
	page_title="Flower Classifier",
	page_icon="🌸",
	layout="centered"
)

# Заголовок
st.title("🌸 Классификатор цветов")
st.write(
	"Загрузите изображение цветка, "
	"и нейросеть попробует определить его вид."
)

# Загрузка модели
@st.cache_resource
def load_model():
	return tf.keras.models.load_model(
	"flower_classifier_augmented.keras"
	)

model = load_model()

# Загрузка изображения
uploaded_file = st.file_uploader(
	"Выберите фотографию цветка",
	type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
	image = Image.open(uploaded_file).convert("RGB")
	st.image(image, caption="Загруженное изображение")

	st.success("Изображение успешно загружено!")

	# Подготовка изображения
	image = image.resize((224, 224))
	image_array = np.array(image)
	image_array = image_array / 255.0
	image_array = np.expand_dims(image_array, axis=0)

	# Распознавание цветка
	predictions = model.predict(image_array)
	predicted_class = np.argmax(predictions[0])

	# Получение названия цветка
	import json
	with open("class_names.json", "r", encoding="utf-8") as f:
		class_names = json.load(f)

	flower_name = class_names[predicted_class]
	confidence = predictions[0][predicted_class] * 100

	st.subheader("Результат распознавания")
	st.write("Предполагаемый вид цветка:", flower_name)
	st.write(f"Уверенность модели: {confidence:.2f}%")