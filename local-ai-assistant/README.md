# Local AI Assistant (Windows, Local-first)

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python scripts\init_db.py

# ORQUESTA-CHAT

Asistente de IA local para Windows orientado a la gestión segura de archivos y carpetas mediante lenguaje natural, con arquitectura **backend + frontend**, memoria conversacional, confirmaciones por nivel de riesgo y una base preparada para seguir evolucionando hacia un asistente local más completo.

---

## Tabla de contenidos

- [Visión general](#visión-general)
- [Objetivos del proyecto](#objetivos-del-proyecto)
- [Características principales](#características-principales)
- [Arquitectura](#arquitectura)
- [Tecnologías utilizadas](#tecnologías-utilizadas)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Funcionamiento general](#funcionamiento-general)
- [Funcionalidades implementadas](#funcionalidades-implementadas)
- [Sistema de seguridad y confirmaciones](#sistema-de-seguridad-y-confirmaciones)
- [Instalación](#instalación)
- [Ejecución del proyecto](#ejecución-del-proyecto)
- [Endpoints principales](#endpoints-principales)
- [Ejemplos de uso](#ejemplos-de-uso)
- [Estado actual del proyecto](#estado-actual-del-proyecto)
- [Líneas de mejora futura](#líneas-de-mejora-futura)
- [Aprendizajes técnicos del proyecto](#aprendizajes-técnicos-del-proyecto)
- [Autor](#autor)

---

## Visión general

**ORQUESTA-CHAT** es un asistente local desarrollado para Windows que permite interactuar con el sistema de archivos de forma natural, segura y controlada.

La idea principal del proyecto es que el usuario no tenga que depender únicamente de rutas manuales, exploradores de archivos o comandos escritos de forma rígida, sino que pueda pedir acciones con lenguaje natural como:

- “mírame el escritorio”
- “léeme ese archivo”
- “renómbralo a notas_v2.txt”
- “muévelo a documentos”
- “guárdame esta conversación como ORQUESTA”

El sistema interpreta estas peticiones, valida si la acción es segura, decide si requiere confirmación y responde con una salida estructurada. De este modo, el proyecto combina **experiencia conversacional**, **control operativo**, **seguridad** y **modularidad técnica**.

---

## Objetivos del proyecto

Los objetivos principales de ORQUESTA-CHAT son los siguientes:

1. Construir un asistente local capaz de entender órdenes naturales relacionadas con archivos y carpetas.
2. Permitir operaciones útiles del entorno local sin perder el control del usuario.
3. Incorporar una capa de seguridad basada en rutas permitidas y validaciones previas.
4. Clasificar las acciones por nivel de riesgo para exigir confirmaciones adecuadas.
5. Añadir memoria conversacional para que el usuario pueda referirse a elementos recientes de forma natural.
6. Diseñar una arquitectura escalable que permita futuras mejoras en inteligencia conversacional, automatización y aprendizaje.

---

## Características principales

### Interacción en lenguaje natural
El asistente puede interpretar peticiones expresadas de forma flexible, sin obligar al usuario a usar comandos exactos.

Ejemplos:
- “mírame documentos”
- “a ver si hay un txt llamado notas”
- “léelo”
- “muévelo a descargas”

### Operaciones sobre archivos y carpetas
Actualmente el sistema permite:
- listar carpetas y archivos
- listar solo archivos `.txt`
- listar solo carpetas
- leer archivos `.txt`
- crear carpetas
- crear carpetas con un archivo de texto dentro
- mover archivos
- renombrar archivos
- preparar la organización de carpetas por tipo de archivo

### Memoria conversacional y semántica
El asistente conserva contexto de la conversación para poder resolver referencias como:
- “esa carpeta”
- “ese archivo”
- “léelo”
- “renómbralo”
- “muévelo”

Además, guarda información útil como:
- última carpeta relevante
- último archivo leído
- última ubicación revisada
- último listado mostrado
- última entidad mencionada

### Seguridad por rutas permitidas
El sistema solo permite actuar dentro de ubicaciones definidas como seguras, como por ejemplo:
- Escritorio
- Documentos
- Descargas

Cualquier intento fuera de estas zonas se bloquea.

### Confirmaciones según el nivel de riesgo
Las acciones no se tratan todas igual. El sistema clasifica el riesgo y aplica uno de estos comportamientos:
- sin confirmación para lectura o listado
- confirmación simple para creaciones
- confirmación reforzada para acciones sensibles como mover o renombrar

### Ayuda técnica local
El asistente también puede proporcionar ayuda rápida relacionada con desarrollo y entorno local, por ejemplo en:
- PowerShell
- Git
- Docker
- Python / FastAPI
- React
- PHP
- MySQL

### Generación limitada de código
Puede proponer pequeños bloques de código o ayuda técnica orientada a mejoras concretas del sistema o scripts de utilidad.

---

## Arquitectura

El proyecto está dividido en dos partes principales: **backend** y **frontend**.

### Backend
El backend está desarrollado con **FastAPI** y contiene la lógica principal del asistente. Entre sus responsabilidades se encuentran:

- recibir mensajes del usuario
- interpretar intenciones
- resolver contexto conversacional
- validar rutas seguras
- clasificar el nivel de riesgo
- preparar previsualizaciones de acciones
- devolver respuestas estructuradas al frontend

El backend incluye además:
- orquestador principal
- parser de intenciones
- predictor ML de apoyo
- utilidades de seguridad
- lógica de búsqueda aproximada
- gestión de memoria conversacional

### Frontend
El frontend está desarrollado con **React + TypeScript** y actúa como interfaz conversacional.

Se encarga de:
- mostrar la conversación
- enviar mensajes al backend
- representar el estado de las acciones
- mostrar el nivel de riesgo
- gestionar confirmaciones
- presentar una experiencia más cercana a un producto usable

---

## Tecnologías utilizadas

### Backend
- Python
- FastAPI
- Uvicorn

### Frontend
- React
- TypeScript
- Vite
- CSS personalizado
- Lucide React

### Lógica y soporte IA
- Parser de intenciones
- Memoria corta y memoria semántica
- Predictor ML con PyTorch
- Búsqueda aproximada de nombres de archivo
- Clasificación de acciones por riesgo

### Entorno de trabajo
- Windows
- PowerShell
- Visual Studio Code

---

## Estructura del proyecto

La estructura general del proyecto se organiza de forma modular. Una posible distribución es la siguiente:

```bash
project-root/
│
├── apps/
│   ├── api/
│   │   ├── main.py
│   │   └── routes/
│   │       ├── system.py
│   │       ├── actions.py
│   │       ├── recommendations.py
│   │       ├── anomalies.py
│   │       └── chat.py
│   │
│   ├── agent/
│   │   ├── orchestrator.py
│   │   ├── intent_parser.py
│   │   ├── preference_updater.py
│   │   └── small_talk.py
│   │
│   ├── ml/
│   │   └── infer.py
│   │
│   └── tools/
│       ├── fuzzy_files.py
│       ├── safe_paths.py
│       └── file_tools.py
│
├── ui/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── ...
│   └── package.json
│
├── scripts/
│   └── run_api.py
│
├── dist/
│   └── LocalAssistantAPI.exe
│
├── requirements.txt
└── README.md