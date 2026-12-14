namespace EdgeBrain.Features.Figure;

public sealed record FigureMeasures(
    double[] Centro,
    double MeanRadius,
    double RelativeSpread,
    double MinX,
    double MinY,
    double MaxX,
    double MaxY,
    double AreaRatio);

// Shape rules run in code, not in the model: Gemma 4 E4B could not apply them reliably from raw points.
public static class FigureRules
{
    public const double RoundSpread = 0.05;
    public const double LineAreaRatio = 0.15;
    public const double TriangleAreaMin = 0.35;
    public const double TriangleAreaMax = 0.65;
    public const double SquareAspectTolerance = 0.1;

    public static FigureMeasures Measure(double[][] points)
    {
        var cx = points.Average(p => p[0]);
        var cy = points.Average(p => p[1]);
        var distances = points.Select(p => Math.Sqrt(Math.Pow(p[0] - cx, 2) + Math.Pow(p[1] - cy, 2))).ToArray();
        var meanRadius = distances.Average();
        var sd = Math.Sqrt(distances.Select(d => Math.Pow(d - meanRadius, 2)).Average());
        var relativeSpread = meanRadius > 0 ? sd / meanRadius : double.PositiveInfinity;

        var minX = points.Min(p => p[0]);
        var maxX = points.Max(p => p[0]);
        var minY = points.Min(p => p[1]);
        var maxY = points.Max(p => p[1]);

        // Shoelace area of the outline in the order given, relative to its bounding box.
        var shoelace = 0.0;
        for (var i = 0; i < points.Length; i++)
        {
            var a = points[i];
            var b = points[(i + 1) % points.Length];
            shoelace += a[0] * b[1] - b[0] * a[1];
        }

        var boxArea = (maxX - minX) * (maxY - minY);
        var areaRatio = boxArea > 0 ? Math.Abs(shoelace) / 2 / boxArea : 0;

        return new FigureMeasures([cx, cy], meanRadius, relativeSpread, minX, minY, maxX, maxY, areaRatio);
    }

    public static FigureResponse Describe(FigureMeasures m)
    {
        var center = m.Centro;
        if (m.RelativeSpread < RoundSpread)
        {
            return new FigureResponse("circulo", center, m.MeanRadius, null);
        }

        if (m.AreaRatio < LineAreaRatio)
        {
            return new FigureResponse("linea", center, null, null);
        }

        if (m.AreaRatio is >= TriangleAreaMin and <= TriangleAreaMax)
        {
            return new FigureResponse("triangulo", center, null, null);
        }

        var width = m.MaxX - m.MinX;
        var height = m.MaxY - m.MinY;
        var aspect = height > 0 ? width / height : double.PositiveInfinity;
        var figura = Math.Abs(aspect - 1) <= SquareAspectTolerance ? "cuadrado" : "rectangulo";
        double[][] corners =
        [
            [m.MinX, m.MinY],
            [m.MaxX, m.MinY],
            [m.MaxX, m.MaxY],
            [m.MinX, m.MaxY],
        ];
        return new FigureResponse(figura, [(m.MinX + m.MaxX) / 2, (m.MinY + m.MaxY) / 2], null, corners);
    }
}
