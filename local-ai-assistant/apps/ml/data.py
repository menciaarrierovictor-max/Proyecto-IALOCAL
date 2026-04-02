from __future__ import annotations

INTENT_LABELS = [
    "unknown",
    "small_talk",
    "self_review",
    "list_directory",
    "read_text_file",
    "make_dir",
    "make_dir_with_txt",
    "move_file",
    "rename_file",
    "organize_folder",
]

LABEL_TO_ID = {label: idx for idx, label in enumerate(INTENT_LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

TRAIN_SAMPLES = [
    ("hola", "small_talk"),
    ("buenas", "small_talk"),
    ("que tal", "small_talk"),
    ("como estas", "small_talk"),
    ("gracias", "small_talk"),
    ("quien eres", "small_talk"),
    ("ayuda", "small_talk"),

    ("como podriamos mejorarte", "self_review"),
    ("que te falta", "self_review"),
    ("en que fallas", "self_review"),
    ("hazte una autoevaluacion", "self_review"),
    ("que necesitas mejorar", "self_review"),
    ("como ser mas estable", "self_review"),

    ("listame el contenido del escritorio", "list_directory"),
    ("lista documentos", "list_directory"),
    ("que hay en el escritorio", "list_directory"),
    ("muestrame archivos de documentos", "list_directory"),
    ("ver contenido de descargas", "list_directory"),
    ("listame la carpeta proyecto", "list_directory"),

    ("lee notas.txt del escritorio", "read_text_file"),
    ("leeme un txt", "read_text_file"),
    ("abre el txt ideas", "read_text_file"),
    ("muestrame el txt prueba", "read_text_file"),
    ("lee el archivo de texto", "read_text_file"),
    ("leer txt del escritorio", "read_text_file"),

    ("crea una carpeta llamada pruebas", "make_dir"),
    ("hazme una carpeta en documentos", "make_dir"),
    ("creame la carpeta trabajo", "make_dir"),
    ("crea una carpeta en escritorio", "make_dir"),
    ("haz una carpeta llamada fotos", "make_dir"),

    ("crea una carpeta con un txt dentro", "make_dir_with_txt"),
    ("hazme una carpeta llamada notas con un txt dentro", "make_dir_with_txt"),
    ("crea una carpeta y un txt dentro", "make_dir_with_txt"),
    ("haz una carpeta con txt", "make_dir_with_txt"),

    ("mueve factura.pdf a documentos", "move_file"),
    ("mueveme notas.txt a descargas", "move_file"),
    ("mueve imagen.png al escritorio", "move_file"),
    ("mueve el archivo informe.docx a documentos", "move_file"),

    ("renombra viejo.txt a nuevo.txt", "rename_file"),
    ("renombra notas.txt a apuntes.txt", "rename_file"),
    ("quiero renombrar prueba.txt a prueba_final.txt", "rename_file"),

    ("organiza el escritorio", "organize_folder"),
    ("organizame documentos", "organize_folder"),
    ("ordena mi carpeta de descargas", "organize_folder"),
    ("organiza la carpeta escritorio", "organize_folder"),

    ("abre spotify", "unknown"),
    ("pon musica", "unknown"),
    ("apaga el ordenador", "unknown"),
    ("abre chrome", "unknown"),
    ("quiero ver una pelicula", "unknown"),
]