
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time

print("=" * 55)
print("🤖 BOT INTELIGENTE PREDICTOR DE CASAS")
print("🇩🇴 REPUBLICA DOMINICANA - PESOS DOMINICANOS")
print("=" * 55)

# ==========================================
# 1. CONFIGURACION
# ==========================================

torch.manual_seed(42)

# 8 CARACTERISTICAS:
# 0 = metros cuadrados
# 1 = habitaciones
# 2 = baños
# 3 = niveles
# 4 = antigüedad
# 5 = distancia al supermercado
# 6 = piscina (0 o 1)
# 7 = patio (0 o 1)

cantidad_casas = 400

# ==========================================
# 2. GENERAR CASAS DE ENTRENAMIENTO
# ==========================================

metros = torch.randint(50, 301, (cantidad_casas, 1)).float()

habitaciones = torch.randint(1, 7, (cantidad_casas, 1)).float()

banos = torch.randint(1, 5, (cantidad_casas, 1)).float()

niveles = torch.randint(1, 4, (cantidad_casas, 1)).float()

antiguedad = torch.randint(0, 41, (cantidad_casas, 1)).float()

distancia_super = torch.randint(50, 3001, (cantidad_casas, 1)).float()

piscina = torch.randint(0, 2, (cantidad_casas, 1)).float()

patio = torch.randint(0, 2, (cantidad_casas, 1)).float()


entrada_casas = torch.cat([
    metros,
    habitaciones,
    banos,
    niveles,
    antiguedad,
    distancia_super,
    piscina,
    patio
], dim=1)


# ==========================================
# 3. CREAR ETIQUETAS EN PESOS DOMINICANOS
# ==========================================

# Valores simulados para fines educativos.
# No representan tasaciones reales.

precio = (
    2500000
    + metros * 55000
    + habitaciones * 350000
    + banos * 500000
    + niveles * 250000
    - antiguedad * 45000
    - distancia_super * 250
    + piscina * 2200000
    + patio * 700000
)

# Agregar pequeñas variaciones aleatorias
ruido = torch.randn(cantidad_casas, 1) * 350000

etiquetas = precio + ruido

# Evitar precios negativos
etiquetas = torch.clamp(etiquetas, min=1000000)


# ==========================================
# 4. NORMALIZAR LOS DATOS
# ==========================================

media_entrada = entrada_casas.mean(dim=0)

desviacion_entrada = entrada_casas.std(dim=0)

entrada_normalizada = (
    entrada_casas - media_entrada
) / (desviacion_entrada + 1e-8)

# Trabajaremos los precios en millones
etiquetas_normalizadas = etiquetas / 1000000


# ==========================================
# 5. DIVIDIR ENTRENAMIENTO Y PRUEBA
# ==========================================

indices = torch.randperm(cantidad_casas)

cantidad_entrenamiento = int(cantidad_casas * 0.8)

indices_train = indices[:cantidad_entrenamiento]

indices_test = indices[cantidad_entrenamiento:]

X_train = entrada_normalizada[indices_train]

Y_train = etiquetas_normalizadas[indices_train]

X_test = entrada_normalizada[indices_test]

Y_test = etiquetas_normalizadas[indices_test]


# ==========================================
# 6. CREAR RED NEURONAL
# ==========================================

modelo = nn.Sequential(

    nn.Linear(8, 64),

    nn.ReLU(),

    nn.Linear(64, 128),

    nn.ReLU(),

    nn.Linear(128, 64),

    nn.ReLU(),

    nn.Linear(64, 32),

    nn.ReLU(),

    nn.Linear(32, 1)

)

optimizador = torch.optim.Adam(
    modelo.parameters(),
    lr=0.001
)

perdida = nn.MSELoss()

historial_loss = []

epocas = 3000


# ==========================================
# 7. ENTRENAMIENTO
# ==========================================

print("\n🤖 INICIANDO ENTRENAMIENTO...")
print("=" * 55)

for epoca in range(epocas):

    modelo.train()

    prediccion = modelo(X_train)

    loss = perdida(prediccion, Y_train)

    optimizador.zero_grad()

    loss.backward()

    optimizador.step()

    historial_loss.append(loss.item())

    if (epoca + 1) % 300 == 0:

        print(
            f"EPOCA: {epoca + 1} | "
            f"ERROR LOSS: {loss.item():.6f}"
        )


# ==========================================
# 8. EVALUAR EL MODELO
# ==========================================

modelo.eval()

with torch.no_grad():

    predicciones_test = modelo(X_test)

    error_test = perdida(
        predicciones_test,
        Y_test
    )

    mae = torch.mean(
        torch.abs(predicciones_test - Y_test)
    )

    print("\n" + "=" * 55)
    print("📊 EVALUACION DEL MODELO")
    print("=" * 55)

    print(f"ERROR MSE: {error_test.item():.6f}")

    print(
        f"ERROR PROMEDIO: RD$ {mae.item() * 1000000:,.2f}"
    )


# ==========================================
# 9. PROBAR CASAS NUEVAS
# ==========================================

prueba_casas = torch.tensor([

    # m2, hab, baños, niveles, años,
    # distancia, piscina, patio

    [80,  2, 1, 1, 15, 500, 0, 1],

    [120, 3, 2, 2, 10, 300, 1, 1],

    [150, 4, 3, 2, 5,  200, 1, 1],

    [200, 5, 3, 2, 2,  100, 1, 1],

    [250, 5, 4, 3, 0,  150, 1, 1],

    [100, 3, 2, 1, 20, 2000, 0, 0],

    [180, 4, 3, 2, 8,  700, 0, 1],

    [300, 6, 4, 3, 1,  100, 1, 1]

], dtype=torch.float32)


# Normalizar las nuevas casas
prueba_normalizada = (
    prueba_casas - media_entrada
) / (desviacion_entrada + 1e-8)


# ==========================================
# 10. PREDICCIONES
# ==========================================

print("\n")
print("=" * 55)
print("🤖 BOT: PREDICCIONES DE CASAS")
print("=" * 55)

time.sleep(2)

with torch.no_grad():

    resultados = modelo(prueba_normalizada)

    # Convertir de millones a pesos
    resultados = resultados * 1000000

    for casa, resultado in zip(
        prueba_casas,
        resultados
    ):

        precio_estimado = resultado.item()

        print("\n🏠 CASA ANALIZADA")
        print("-" * 40)

        print(f"METROS CUADRADOS: {casa[0].item():.0f} m2")

        print(f"HABITACIONES: {casa[1].item():.0f}")

        print(f"BAÑOS: {casa[2].item():.0f}")

        print(f"NIVELES: {casa[3].item():.0f}")

        print(f"ANTIGÜEDAD: {casa[4].item():.0f} años")

        print(
            f"SUPERMERCADO: {casa[5].item():.0f} metros"
        )

        print(
            f"PISCINA: {'SI' if casa[6].item() == 1 else 'NO'}"
        )

        print(
            f"PATIO: {'SI' if casa[7].item() == 1 else 'NO'}"
        )

        print("-" * 40)

        print(
            f"💰 PRECIO ESTIMADO: RD$ {precio_estimado:,.2f}"
        )


# ==========================================
# 11. GRAFICA DEL ENTRENAMIENTO
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    historial_loss,
    color="blue",
    label="LOSS DEL MODELO"
)

plt.title("ENTRENAMIENTO DE LA INTELIGENCIA ARTIFICIAL")

plt.xlabel("EPOCAS")

plt.ylabel("ERROR LOSS")

plt.legend()

plt.grid()

plt.show()


# ==========================================
# 12. FINALIZAR
# ==========================================

print("\n")
print("=" * 55)

print("🤖 BOT: ENTRENAMIENTO FINALIZADO")

print("🇩🇴 PREDICTOR DE CASAS RD$")

print("=" * 55)
