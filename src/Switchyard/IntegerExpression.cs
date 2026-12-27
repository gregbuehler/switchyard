namespace Switchyard;

// A tiny, closed grammar for executable code tasks. No compiler, reflection,
// subprocesses, identifiers other than x and y, or unbounded evaluation.
internal ref struct IntegerExpression(ReadOnlySpan<char> input, int x, int y)
{
    private readonly ReadOnlySpan<char> text = input;
    private int pos;

    internal static bool Passes(string answer, int[][] examples)
    {
        if (answer.Length is 0 or > 256)
            return false;
        try
        {
            foreach (var row in examples)
            {
                var expression = new IntegerExpression(answer, row[0], row[1]);
                if (expression.Sum() != row[2] || expression.Peek() != '\0' || expression.pos != answer.Length)
                    return false;
            }
            return true;
        }
        catch (Exception e) when (e is FormatException or ArithmeticException)
        {
            return false;
        }
    }

    private char Peek()
    {
        while (pos < text.Length && char.IsWhiteSpace(text[pos]))
            pos++;
        return pos < text.Length ? text[pos] : '\0';
    }

    private int Sum()
    {
        int value = Product();
        while (Peek() is '+' or '-')
        {
            var op = text[pos++];
            value = op == '+' ? checked(value + Product()) : checked(value - Product());
        }
        return value;
    }

    private int Product()
    {
        int value = Atom();
        while (Peek() is '*' or '/' or '%')
        {
            var op = text[pos++];
            var rhs = Atom();
            value = op == '*' ? checked(value * rhs) : op == '/' ? value / rhs : value % rhs;
        }
        return value;
    }

    private int Atom()
    {
        char current = Peek();
        pos++;
        if (current == 'x') return x;
        if (current == 'y') return y;
        if (current == '-') return checked(-Atom());
        if (current == '(')
        {
            var result = Sum();
            if (Peek() != ')')
                throw new FormatException();
            pos++;
            return result;
        }
        if (!char.IsAsciiDigit(current))
            throw new FormatException();
        int number = current - '0';
        while (pos < text.Length && char.IsAsciiDigit(text[pos]))
            number = checked(number * 10 + (text[pos++] - '0'));
        return number;
    }
}
