import unittest

from metodos_numericos_app import PointsTable, biseccion, newton_raphson


class BiseccionTests(unittest.TestCase):
    def test_reconoce_raices_en_ambos_extremos(self):
        self.assertEqual(biseccion(lambda x: x, 0.0, 1.0), (0.0, 0, [0.0]))
        self.assertEqual(biseccion(lambda x: x - 1, 0.0, 1.0), (1.0, 0, [1.0]))

    def test_converge_con_intervalo_y_residuo_dentro_de_la_tolerancia(self):
        f = lambda x: x * x - 2
        raiz, iteraciones, historial = biseccion(f, 1.0, 2.0, tol=1e-6)
        self.assertAlmostEqual(raiz, 2 ** 0.5, delta=1e-6)
        self.assertLessEqual(abs(f(raiz)), 1e-6)
        self.assertEqual(iteraciones, len(historial))

    def test_rechaza_un_cambio_de_signo_en_un_polo(self):
        with self.assertRaisesRegex(RuntimeError, "continuidad"):
            biseccion(lambda x: 1 / x, -1.0, 2.0)

    def test_rechaza_tolerancia_no_positiva(self):
        with self.assertRaisesRegex(ValueError, "tolerancia"):
            biseccion(lambda x: x, -1.0, 1.0, tol=0.0)


class NewtonRaphsonTests(unittest.TestCase):
    def test_reconoce_la_raiz_inicial_con_derivada_cero(self):
        self.assertEqual(newton_raphson(lambda x: x * x, lambda x: 2 * x, 0.0),
                         (0.0, 0, [0.0]))

    def test_un_paso_pequeno_no_basta_si_el_residuo_es_grande(self):
        with self.assertRaisesRegex(RuntimeError, "tolerancia"):
            newton_raphson(lambda x: 1.0, lambda x: 1e16, 0.0)


class ClipboardPointsTests(unittest.TestCase):
    def test_acepta_comas_decimales_en_columnas_de_excel(self):
        pares = PointsTable.clipboard_points("x\ty\n1,5\t2,7\n3,5\t4,7")
        self.assertEqual(pares, [("1,5", "2,7"), ("3,5", "4,7")])

    def test_no_confunde_un_decimal_con_dos_columnas_si_la_segunda_esta_vacia(self):
        with self.assertRaises(ValueError):
            PointsTable.clipboard_points("x\ty\n1,5\t")


if __name__ == "__main__":
    unittest.main()
