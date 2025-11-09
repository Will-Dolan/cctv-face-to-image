# imaging deps
import cv2
import face_recognition

# time/filename deps
import time
from datetime import datetime

# gemini deps
from google import genai
from PIL import Image
from io import BytesIO

# system interaction deps
import os
from dotenv import load_dotenv
load_dotenv()

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
prompt = (
	'Turn this face into a photorealistic mug shot. Resemble the Trump mugshot from Georgia if possible.'
)

def edit_image_with_ai(client, image_path, prompt, output_path=None):
	image = Image.open(image_path)
	response = client.models.generate_content(
		model="gemini-2.5-flash-image",
		contents=[prompt, image],
	)
	
	for part in response.candidates[0].content.parts:
		if part.text is not None:
			print(part.text)
		elif part.inline_data is not None:
			image = Image.open(BytesIO(part.inline_data.data))
			image.save(output_path)
	
	return output_path

def main(dir='frames/', generate=False):

	cap = cv2.VideoCapture(0)
	buffer = 100
	
	if not os.path.exists(dir):
		os.mkdir(dir)
	now = datetime.now()
	if not os.path.exists(dir+str(now)):
		os.mkdir(dir+str(now))
	path = dir + str(now)

	if not cap.isOpened():
		print("Error: Could not open webcam")
		exit()

	cached_face_encodings = []
	face_cascade = cv2.CascadeClassifier(
		cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
	)

	try:
		while True:
			ret, frame = cap.read()
			
			if not ret:
				print("Error: Failed to read frame")
				continue
			
			gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
			faces = face_cascade.detectMultiScale(gray, 1.3, 5)
			
			print('Found faces:', len(faces))
			if len(faces) > 0:
				timestamp = datetime.now().timestamp()
				for i, (x, y, w, h) in enumerate(faces):
					print(x, y, w, h, len(frame[0]), len(frame))
					face_crop = frame[
						max(y-buffer, 0) : min(y+h+buffer, len(frame)),
						max(x-buffer, 0) : min(x+w+buffer, len(frame[0]))
					]

					normalized_crop = face_crop[:, :, ::-1]
					normalized_crop = cv2.cvtColor(normalized_crop , cv2.COLOR_BGR2RGB)

					face_encoding = face_recognition.face_encodings(normalized_crop)
					if len(face_encoding) > 0:
						encoding = face_encoding[0]
						matches = face_recognition.compare_faces(cached_face_encodings, encoding, tolerance=0.6)
						if not any(matches):
							cached_face_encodings.append(encoding)
							cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
						else:
							print(f'Face {i} already found')
							continue

					filename = f"{path}/face_{timestamp}_{i}.png"
					cv2.imwrite(filename, face_crop)
					frame_fn = f'{path}/frame_{timestamp}_{i}.png'
					cv2.imwrite(frame_fn, frame)

					if generate:
						print(f"Face detected! Saved: {filename}")
						output_path = edit_image_with_ai(client, filename, prompt, f'{path}/{timestamp}_{i}.png')
						print(f'Saved to {output_path}')
				
			cv2.imshow("Webcam Feed", frame)	
			
			if cv2.waitKey(1) & 0xFF == ord('q'):
				break
			
			time.sleep(0.2)

	except KeyboardInterrupt:
		print("Stopped by user")

	finally:
		cap.release()
		cv2.destroyAllWindows()
		print('done')


		
if __name__=='__main__':
	path = 'frames/'
	generate = False

	main(path, generate)