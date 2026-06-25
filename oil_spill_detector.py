import numpy as np
import cv2
import os
from PIL import Image
import matplotlib.pyplot as plt

class OilSpillDetector:
    def __init__(self):
        self.pixel_to_area_ratio = None
        
    def preprocess_image(self, image_path, target_size=(512, 512)):
        """Загрузка и предобработка PNG изображения"""
        try:
            # Загрузка изображения
            image = cv2.imread(image_path)
            if image is None:
                # Альтернативная загрузка через PIL
                pil_image = Image.open(image_path)
                image = np.array(pil_image)
                if len(image.shape) == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Конвертация в RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Сохранение оригинального размера для масштаба
            original_height, original_width = image.shape[:2]
            
            # Ресайз
            image = cv2.resize(image, target_size)
            
            # Нормализация
            image = image.astype(np.float32) / 255.0
            
            # Автоматическая оценка масштаба
            self._estimate_scale(original_width, original_height)
            
            return image
            
        except Exception as e:
            print(f"Ошибка загрузки изображения: {e}")
            return None
    
    def _estimate_scale(self, width, height):
        """Оценка масштаба на основе размера изображения"""
        # Предположим типичное покрытие 10x10 км для спутникового снимка
        typical_coverage_sq_m = 100000000  # 100 км²
        image_area_pixels = width * height
        self.pixel_to_area_ratio = typical_coverage_sq_m / image_area_pixels
    
    def detect_oil_spill(self, image_path, threshold=0.3):
        """Обнаружение нефтяных разливов"""
        # Загрузка и предобработка
        image = self.preprocess_image(image_path)
        if image is None:
            return None
        
        original_image = (image * 255).astype(np.uint8)
        
        # Обнаружение разливов на основе цвета и текстуры
        oil_mask = self._color_texture_detection(image)
        
        # Постобработка
        oil_mask = self._postprocess_mask(oil_mask)
        
        # Расчет площади
        area_results = self._calculate_area(oil_mask)
        
        # Поиск контуров
        contours = self._find_contours(oil_mask)
        
        return {
            'original_image': original_image,
            'oil_mask': oil_mask,
            'contours': contours,
            'area_pixels': area_results['pixels'],
            'area_sq_meters': area_results['sq_meters'],
            'bounding_boxes': area_results['bounding_boxes']
        }
    
    def _color_texture_detection(self, image):
        """Обнаружение на основе цвета и текстуры"""
        # Конвертация в различные цветовые пространства
        hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        
        # Нефтяные разливы обычно темные в RGB
        rgb_dark = np.all(image < 0.3, axis=2)
        
        # В HSV: низкая насыщенность, низкая/value
        hsv_dark = (hsv[:, :, 2] < 80)  # Темные области
        
        # В LAB: специфические характеристики
        lab_dark = lab[:, :, 0] < 80  # Яркостный канал
        
        # Комбинирование масок
        combined_mask = np.zeros_like(rgb_dark, dtype=np.uint8)
        combined_mask[(rgb_dark | hsv_dark | lab_dark)] = 255
        
        # Анализ текстуры - нефтяные пятна обычно имеют гладкую текстуру
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(sobelx**2 + sobely**2)
        
        # Гладкие области (низкий градиент)
        smooth_areas = gradient < 30
        combined_mask[smooth_areas & (combined_mask == 255)] = 255
        combined_mask[~smooth_areas & (combined_mask == 255)] = 0
        
        return combined_mask
    
    def _postprocess_mask(self, mask):
        """Постобработка маски для удаления шума"""
        # Морфологические операции
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Удаление маленьких объектов
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 50:
                cv2.fillPoly(mask, [contour], 0)
        
        return mask
    
    def _find_contours(self, mask):
        """Нахождение контуров разливов"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours
    
    def _calculate_area(self, mask):
        """Расчет площади разливов"""
        area_pixels = np.sum(mask > 0)
        
        area_sq_meters = None
        if self.pixel_to_area_ratio:
            area_sq_meters = area_pixels * self.pixel_to_area_ratio
        
        contours = self._find_contours(mask)
        bounding_boxes = []
        for contour in contours:
            if cv2.contourArea(contour) > 50:
                x, y, w, h = cv2.boundingRect(contour)
                bounding_boxes.append({
                    'x': x, 'y': y, 'width': w, 'height': h,
                    'area_pixels': cv2.contourArea(contour)
                })
        
        return {
            'pixels': area_pixels,
            'sq_meters': area_sq_meters,
            'bounding_boxes': bounding_boxes
        }
    
    def set_scale_manual(self, meters_per_pixel):
        """Ручная установка масштаба"""
        self.pixel_to_area_ratio = meters_per_pixel ** 2
    
    def visualize_results(self, results, save_path=None):
        """Визуализация результатов"""
        if results is None:
            print("Нет результатов для визуализации")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Оригинальное изображение
        axes[0].imshow(results['original_image'])
        axes[0].set_title('Исходное изображение')
        axes[0].axis('off')
        
        # Маска разливов
        axes[1].imshow(results['oil_mask'], cmap='hot')
        axes[1].set_title('Обнаруженные разливы')
        axes[1].axis('off')
        
        # Наложение результатов
        overlay = results['original_image'].copy()
        contours = results['contours']
        
        # Рисование контуров
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)
        
        # Заливка разливов полупрозрачным красным
        mask_rgb = np.zeros_like(overlay)
        mask_rgb[results['oil_mask'] > 0] = [255, 0, 0]
        overlay = cv2.addWeighted(overlay, 0.7, mask_rgb, 0.3, 0)
        
        axes[2].imshow(overlay)
        axes[2].set_title('Результат обнаружения')
        axes[2].axis('off')
        
        # Информация о площади
        area_info = f"Площадь разлива: {results['area_pixels']} px²"
        if results['area_sq_meters']:
            area_info += f"\n({results['area_sq_meters']:.0f} м² / {results['area_sq_meters']/10000:.2f} га)"
        
        plt.figtext(0.5, 0.01, area_info, ha='center', fontsize=12, 
                   bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150, facecolor='white')
        
        plt.show()

def main():
    """Основная функция"""
    detector = OilSpillDetector()
    
    # Получение пути к изображению от пользователя
    image_path = input("Введите путь к PNG изображению: ").strip().strip('"')
    
    if not os.path.exists(image_path):
        print(f"Файл {image_path} не найден!")
        print("Создание демонстрационного изображения...")
        image_path = create_demo_image()
    
    # Обработка изображения
    print("🔍 Анализ изображения...")
    results = detector.detect_oil_spill(image_path)
    
    if results:
        # Вывод результатов
        print("\n" + "="*50)
        print("📊 РЕЗУЛЬТАТЫ ОБНАРУЖЕНИЯ")
        print("="*50)
        print(f"Общая площадь разлива: {results['area_pixels']} px²")
        
        if results['area_sq_meters']:
            area_ha = results['area_sq_meters'] / 10000
            print(f"Приблизительная площадь: {results['area_sq_meters']:.0f} м² ({area_ha:.2f} га)")
        else:
            print("Для расчета площади в метрах используйте set_scale_manual()")
        
        print(f"Количество обнаруженных разливов: {len(results['contours'])}")
        
        # Визуализация
        detector.visualize_results(results, "oil_spill_detection_result.png")
        
        # Сохранение маски
        cv2.imwrite("oil_mask.png", results['oil_mask'])
        print("💾 Маска сохранена как 'oil_mask.png'")
        
    else:
        print("❌ Не удалось обработать изображение")

def create_demo_image():
    """Создание демонстрационного PNG изображения"""
    width, height = 800, 600
    
    # Создание фона (арктическая местность)
    background = np.ones((height, width, 3), dtype=np.uint8) * 200
    
    # Добавление текстур (льдины, волны)
    for i in range(100):
        x, y = np.random.randint(0, width), np.random.randint(0, height)
        size = np.random.randint(2, 15)
        brightness = np.random.randint(180, 230)
        cv2.circle(background, (x, y), size, (brightness, brightness, brightness), -1)
    
    # Создание нефтяных разливов
    oil_spills = [
        (200, 150, 70, 35),
        (500, 300, 100, 50),
        (350, 450, 50, 70),
        (150, 350, 60, 25)
    ]
    
    for x, y, w, h in oil_spills:
        # Основное пятно
        cv2.ellipse(background, (x, y), (w, h), 0, 0, 360, (30, 30, 30), -1)
        
        # Радужные разводы
        for i in range(2):
            offset_x = np.random.randint(-15, 15)
            offset_y = np.random.randint(-10, 10)
            smaller_w = max(10, w - np.random.randint(5, 15))
            smaller_h = max(10, h - np.random.randint(5, 10))
            color_val = np.random.randint(40, 80)
            cv2.ellipse(background, (x + offset_x, y + offset_y), 
                       (smaller_w, smaller_h), 0, 0, 360, 
                       (color_val, color_val, color_val), 2)
    
    # Сохранение
    demo_path = "demo_arctic_oil_spill.png"
    cv2.imwrite(demo_path, cv2.cvtColor(background, cv2.COLOR_RGB2BGR))
    print(f"✅ Демо изображение создано: {demo_path}")
    return demo_path

if __name__ == "__main__":
    main()