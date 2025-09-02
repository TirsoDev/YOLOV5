import torch
import cv2
import os

# Carregar o modelo YOLOv5
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # Modelo rápido e leve

def detect_objects_in_video(video_path):
    # Verificar se o arquivo existe
    if not os.path.exists(video_path):
        print(f"Arquivo não encontrado: {video_path}")
        return

    # Abrir o vídeo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro ao abrir o vídeo: {video_path}")
        return

    # Obter FPS do vídeo e calcular delay para manter velocidade original
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 30

    # Classes que vamos detectar
    classes_to_detect = [0, 1, 2, 7]  # Pessoa, Bicicleta, Carro, Caminhão
    class_names = {0: 'Pessoa', 1: 'Bicicleta', 2: 'Carro', 7: 'Caminhão'}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Fim do vídeo ou falha na captura do frame!")
            break

        # Detecção com YOLOv5
        results = model(frame)
        detections = results.xyxy[0]  # xmin, ymin, xmax, ymax, conf, cls

        for *xyxy, conf, cls in detections:
            if int(cls) in classes_to_detect:
                label = class_names[int(cls)]
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                              (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
                cv2.putText(frame, f'{label} {conf:.2f}',
                            (int(xyxy[0]), int(xyxy[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Mostrar o vídeo
        cv2.imshow('Detecção de Objetos: Pessoas, Bicicletas, Carros e Caminhões', frame)

        # Respeitar FPS original
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# Caminho do vídeo
video_path = "pessoas.mp4"  # altere se necessário
detect_objects_in_video(video_path)
