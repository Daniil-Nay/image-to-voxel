# Image to Voxel (3D)

Семинарское ДЗ курса «Проектирование архитектур нейросетей» (seminar_04).
По одному изображению объекта сеть восстанавливает воксельную 3D-модель 64^3.

## Модель
UNet-подобная: 2D-энкодер (SE-attention на ранних уровнях, пространственный
self-attention на поздних), мост в куб 4x4x4, 3D-декодер со skip-связями.
Лосс: 0.6*BCE + 0.4*Dice. Метрики: IoU и Dice. Предсказание экспортируется
в .stl через marching cubes.

## Результат
Лучшая эпоха: IoU 0.985, Dice 0.992 (voxel_size 64, base 32).

## Запуск
```
python image_to_voxel.py train --data_dir data_3dmodel --epochs 20
python image_to_voxel.py infer --data_dir data_3dmodel --ckpt best.pt --index 0 --export_stl out.stl
python image_to_voxel.py synth
```
Данные: пары `<name>.png` + `<name>.stl` в `--data_dir`. Если своих пар нет,
`synth` генерит игрушечный датасет из примитивов. На 6 ГБ VRAM ставить
`--voxel_size 48` или `32` и `--batch_size 2`.
