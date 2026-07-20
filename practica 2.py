import numpy as np  # Para cálculos numéricos y matrices
import matplotlib.pyplot as plt  # Para mostrar imágenes
from skimage import data, img_as_float  # Cargar imagen de prueba
from skimage.transform import resize  # Cambiar tamaño de imagen


# Cargar imagen original (tipo documento)
imagen_original = img_as_float(data.page())

# Redimensionar la imagen a 128x128
imagen_original = resize(imagen_original, (128, 128), anti_aliasing=True)

# Obtener dimensiones de la imagen
alto, ancho = imagen_original.shape


# Crear coordenadas entre 0 y 1
x = np.linspace(0, 1, ancho)
y = np.linspace(0, 1, alto)

# Crear malla de coordenadas (cada píxel tiene un (x,y))
X, Y = np.meshgrid(x, y)


# Crear daño de iluminación artificial (polinomio)
iluminacion_dano = 4.0 * (X - 0.2)**6 + 3.0 * (Y - 0.8)**4 + 2.0 * X**2 * Y**2

# Sumar daño a la imagen original
imagen_danada = imagen_original + iluminacion_dano


# Mostrar imagen original y dañada
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(imagen_original, cmap="gray")
axes[0].set_title("Documento Original")
axes[0].axis("off")

axes[1].imshow(imagen_danada, cmap="gray")
axes[1].set_title("Documento Dañado")
axes[1].axis("off")

plt.show()


#1.. Planteamiento del Modelo: Definir grado máximo del polinomio
d = 9


# Convertir matrices a vectores
x_vec = X.ravel()  # Coordenadas x en vector
y_vec = Y.ravel()  # Coordenadas y en vector
b = imagen_danada.ravel()  # Imagen dañada como vector


# Construcción de la matriz A
columnas = []  # Guardar columnas de A
monomios = []  # Guardar los exponentes (j,k)

# Construir monomios x^j * y^k con j + k ≤ d
for j in range(d + 1):
    for k in range(d + 1 - j):
        columnas.append((x_vec**j) * (y_vec**k))  # Evaluar monomio
        monomios.append((j, k))  # Guardar exponente

# Crear matriz A juntando columnas
A = np.column_stack(columnas)


# Dimensiones de A
m, n = A.shape

print("Dimensiones de A:", A.shape)
print("m =", m, "píxeles de la imagen")
print("n =", n, "monomios del polinomio de grado ≤", d)
#"m" representa el número de píxeles de la imagen dañada, es decir
#  cuántos puntos tenemos en total para analizar. Por otro lado
#  "n" representa cuántos términos tiene el polinomio que estamos usando para modelar la iluminación
#es decir cuántos monomios distintos hay en nuestro modelo.


# Calcular A^T A
ATA = A.T @ A

# Calcular número de condición
cond_ATA = np.linalg.cond(ATA)

print("Número de condición de A^T A:")
print(cond_ATA)


# Precisión de máquina en doble precisión
eps_maquina = 1e-16

# Estimación del error relativo
error_estimado = cond_ATA * eps_maquina

print("\n--- JUSTIFICACIÓN TEÓRICA ---")
print(f"Precisión de máquina (doble precisión): {eps_maquina}")
print(f"Error estimado ≈ κ(A^T A) * ε ≈ {error_estimado}")

# Interpretación automática
if error_estimado > 1e-2:
    print("Se pierden varios dígitos significativos → resultado altamente inestable")
elif error_estimado > 1e-6:
    print("Se pierden algunos dígitos → resultado poco confiable")
else:
    print("Error pequeño → resultado estable (no es el caso aquí)")


# Explicación tipo parcial
print("\nInterpretación teórica:")
print("El número de condición de A^T A es muy grande.")
print("Como la precisión de la máquina es aproximadamente 10^-16,")
print("los errores de redondeo se amplifican por el número de condición.")
print("Esto produce cancelación catastrófica y colapso numérico.")
print("Además, κ(A^T A) ≈ κ(A)^2, lo que agrava aún más la inestabilidad.")



#El problema surge porque al multiplicar A transpuesta por A, amplificamos cualquier desequilibrio que ya existía en A
#El número de condición de A transpuesta por A fue aproximadamente 2.8 por 10 a la potencia de 13
# Esto significa que los errores de redondeo se amplifican enormemente,
#  superando por mucho la capacidad de precisión de la máquina (alrededor de 10 a la menos 16),
#  lo que garantiza un colapso numérico en la solución.




# El Desastre de las Ecuaciones Normales:  Resolver ecuaciones normales usando inversa
try:
    # c = (A^T A)^(-1) A^T b
    c_normal = np.linalg.inv(ATA) @ A.T @ b

    # Estimar iluminación
    iluminacion_estimada = A @ c_normal
    iluminacion_estimada = iluminacion_estimada.reshape(alto, ancho)

    # Restaurar imagen
    restaurada_normal = imagen_danada - iluminacion_estimada + 1.0
    restaurada_normal = np.clip(restaurada_normal, 0, 1)

    # Mostrar resultados
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(imagen_danada, cmap="gray")
    axes[0].set_title("Imagen dañada")
    axes[0].axis("off")

    axes[1].imshow(iluminacion_estimada, cmap="gray")
    axes[1].set_title("Iluminación estimada")
    axes[1].axis("off")

    axes[2].imshow(restaurada_normal, cmap="gray")
    axes[2].set_title("Restauración con ecuaciones normales")
    axes[2].axis("off")

    plt.show()


    # ANÁLISIS 
    

    # Colores ANSI
    ROJO = "\033[91m"
    VERDE = "\033[92m"
    AMARILLO = "\033[93m"
    AZUL = "\033[94m"
    RESET = "\033[0m"

    # Error entre imagen restaurada y original 
    error_restauracion = np.linalg.norm(restaurada_normal - imagen_original) / np.linalg.norm(imagen_original)

    print(f"\n{AZUL}ANÁLISIS DE LA RESTAURACIÓN{RESET}")

    print("\n" + "-"*60)
    print(f"{'Concepto':<30} | {'Resultado'}")
    print("-"*60)

    print(f"{'Error relativo':<30} | {error_restauracion:.6f}")

    if error_restauracion > 0.5:
        interpretacion = ROJO + "Colapso numérico evidente" + RESET
    elif error_restauracion > 0.1:
        interpretacion = AMARILLO + "Método inestable" + RESET
    else:
        interpretacion = VERDE + "Restauración aceptable (no esperado)" + RESET

    print(f"{'Interpretación':<30} | {interpretacion}")
    print("-"*60)


    print(f"\n{AZUL}EXPLICACIÓN (Cancelación Catastrófica){RESET}")
    print("-"*60)
    print(f"{'Paso':<30} | {'Descripción'}")
    print("-"*60)

    print(f"{'Operación clave':<30} | imagen_danada - iluminacion_estimada")
    print(f"{'Problema':<30} | {ROJO}Restar números cercanos{RESET}")
    print(f"{'Efecto numérico':<30} | {ROJO}Pérdida de precisión{RESET}")
    print(f"{'Consecuencia':<30} | {ROJO}Errores dominan resultado{RESET}")
    print(f"{'Resultado final':<30} | {ROJO}Imagen distorsionada{RESET}")

    print("-"*60)

    print("\nConclusión:")
    print("El método de ecuaciones normales es numéricamente inestable para este problema.")


except np.linalg.LinAlgError:
    print("No fue posible invertir A^T A (matriz casi singular)")