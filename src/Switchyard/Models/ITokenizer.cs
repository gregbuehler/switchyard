namespace Switchyard;

internal interface ITokenizer
{
    int Count { get; }
    JsonVocabulary? Json => null;
    NumericVocabulary? Numbers => null;
    bool CanFit(string text, int context);
    List<int> Encode(string text, CancellationToken cancellation = default);
    bool IsEnd(int token);
    ITokenDecoder CreateDecoder();
}

internal interface ITokenDecoder
{
    string Append(int token, bool final);
}
