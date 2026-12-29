"""
Двусторонний Streamlit-компонент для интерактивного 3D-просмотра интерьера (Three.js r147).
Отдаёт `three.min.js` и `index.html` как статические файлы компонента и возвращает
события выбора объектов (Raycaster) обратно в Python.
"""
from __future__ import annotations
import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))

_component_func = components.declare_component(
    "room_3d_viewer",
    path=_COMPONENT_DIR,
)


def mount_room_3d_viewer(
    payload: dict,
    height: int = 640,
    key: str = "room_3d_viewer",
) -> dict | None:
    """
    Монтирует 3D-вьюер в Streamlit и возвращает выбранный пользователем объект/зону
    (или None, если выбора ещё не было).
    """
    return _component_func(
        payload=payload,
        height=int(height),
        key=key,
        default=None,
    )
